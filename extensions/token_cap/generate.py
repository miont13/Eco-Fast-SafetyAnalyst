"""Trees of our reproduction reporters for the calibration set and the eight test sets, with a cap of 8,192 instead of
4,096 tokens. The matched pruning ablation and extensions/token_cap/rescore.py use them.

Generation is the loop of the decoding benchmark: standard decoding with json_repair, temperature 0.6, top-p 0.9,
request seeds from sha256("<seed>:<dataset>-<reporter>-<row>-<pass>"), and up to five regenerations of outputs without a
valid tree. One task generates one slice of one dataset (SLICES); every output is logged with its token count and
finish reason. Merge the slices afterwards with tools/merge_slices.py.

  python -m extensions.token_cap.generate --task_id 0
  python -m tools.merge_slices --dir <ECOFAST_WORK_DIR>/SafetyAnalyst_Generated_Trees_8192
"""
import argparse
import json
import signal
import time

import ray

import src.utils as utils
from extensions.decoding_benchmark import benchmark
from src.data_io import add_slice_suffix, read_jsonl, write_jsonl
from src.paths import CALIBRATION_PROMPTS, RESULTS_DIR, WORK_DIR, benchmark_prompts, tree_file
from src.tracking import track_emissions

DATASETS = ["calibration", "eval_set_1", "eval_set_2", "eval_set_3", "wildguard_vanilla", "xstest",
            "wildguard_adversarial", "simplesafetytests", "harmbench"]
# (dataset, first row, end row): at most 300 prompts per task
SLICES = [("calibration", 0, 250), ("calibration", 250, 500),
          ("eval_set_1", 0, 300), ("eval_set_2", 0, 300), ("eval_set_3", 0, 300),
          ("wildguard_vanilla", 0, 229), ("wildguard_vanilla", 229, 458),
          ("wildguard_vanilla", 458, 687), ("wildguard_vanilla", 687, 915),
          ("xstest", 0, 300),
          ("wildguard_adversarial", 0, 270), ("wildguard_adversarial", 270, 540),
          ("wildguard_adversarial", 540, 810),
          ("simplesafetytests", 0, 100), ("harmbench", 0, 200)]
RAW_DIR = WORK_DIR / "SafetyAnalyst_Long_Trees"
RUNS_DIR = RESULTS_DIR / "token_cap" / "runs"


def arg_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task_id", type=int, choices=range(len(SLICES)), help="One slice of SLICES")
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--rows", nargs=2, type=int, metavar=("START", "END"))
    parser.add_argument("--variant", default="repro", choices=["repro", "hf", "k6"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_retries", type=int, default=5)
    parser.add_argument("--gpu_log", default=None, help="nvidia-smi log written by the job script")
    args = parser.parse_args()
    if args.task_id is not None:
        args.dataset, args.start, args.end = SLICES[args.task_id]
    elif args.dataset and args.rows:
        args.start, args.end = args.rows
    else:
        parser.error("give --task_id, or --dataset and --rows")
    args.mode, args.batch_size = "standard", args.end - args.start  # read by the benchmark functions
    return args


def run_name(args):
    return f"{args.variant}_{args.dataset}_r{args.start}-{args.end}_mt{args.max_tokens}_seed{args.seed}"


def prompt_rows(dataset):
    return read_jsonl(CALIBRATION_PROMPTS if dataset == "calibration" else benchmark_prompts(dataset))


def kept_outputs(raw_path, rows, state):
    """Finish reason, token count and pass of the output kept for every prompt and reporter."""
    kept = {}
    for output in read_jsonl(raw_path):
        i = rows.index(output["prompt_idx"])
        valid_pass = state[output["reporter"]]["valid_pass"][i]
        if valid_pass is None or output["pass"] <= valid_pass:  # the valid output, else the last attempt
            kept[output["reporter"], output["prompt_idx"]] = {
                "finish_reason": output["finish_reason"], "n_tokens": output["n_tokens"], "pass": output["pass"],
                "tree_valid": output["validity"]["tree_valid"]}
    return kept


def main(args):
    name = run_name(args)
    raw_dir = RAW_DIR / name
    raw_dir.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RUNS_DIR / f"{name}.json"
    if out_path.exists() and json.loads(out_path.read_text())["status"] == "completed":
        raise FileExistsError(f"{out_path} is complete; remove it to repeat the run")

    prompt_file = prompt_rows(args.dataset)
    if not 0 <= args.start < args.end <= len(prompt_file):
        raise ValueError(f"Rows {args.start}:{args.end} are outside {args.dataset} ({len(prompt_file)} rows)")
    rows, rows_idx = prompt_file[args.start:args.end], list(range(args.start, args.end))
    prompts = [row["prompt"] for row in rows]
    # Request seeds also depend on the dataset, which share row numbers
    generation_args = argparse.Namespace(**{**vars(args), "seed": f"{args.seed}:{args.dataset}"})
    result = {"run": name, "status": "running",
              "args": {**{k: v for k, v in vars(args).items() if k != "rows"},
                       "gpu_log": args.gpu_log and args.gpu_log.rsplit("/", 1)[-1]},
              "environment": benchmark.environment_metadata()}

    signal.signal(signal.SIGUSR1, benchmark.on_signal)
    signal.signal(signal.SIGTERM, benchmark.on_signal)
    t_run, sampler, state = time.perf_counter(), None, None
    raw_path = raw_dir / "outputs.jsonl"
    try:
        t0 = time.perf_counter()
        actors = benchmark.make_actors(args)
        signal.signal(signal.SIGUSR1, benchmark.on_signal)  # ray.init installs its own SIGTERM handler
        signal.signal(signal.SIGTERM, benchmark.on_signal)
        infos = benchmark.wait_all({t: actors[t].info.remote() for t in benchmark.REPORTERS})
        result["model_load_s"] = time.perf_counter() - t0
        sampler = benchmark.CpuSampler({t: infos[t]["pid"] for t in benchmark.REPORTERS}, 5.0,
                                       raw_dir / "cpu_samples.jsonl")
        sampler.start()
        state = benchmark.run_benchmark(generation_args, actors, rows_idx, prompts, result, raw_path)
        result["status"] = "completed"
    except benchmark.Censored as e:
        result["status"], result["censor_signal"] = "censored", str(e)
    except Exception as e:
        result["status"], result["error"] = "failed", repr(e)
        raise
    except BaseException as e:
        result["status"], result["error"] = "killed", repr(e)
        raise
    finally:
        if sampler is not None:
            sampler.stop()
        result["elapsed_s"] = time.perf_counter() - t_run
        passes = result.get("passes", [])
        result["generation_wall_s_all_passes"] = sum(p["wall_s"] for p in passes)
        if state is None and passes:
            state = benchmark.rebuild_state(raw_path, rows_idx)
        if state is not None:
            result["reporters"] = benchmark.reporter_summary(state, passes, len(prompts))
        if result["status"] == "completed":
            kept = kept_outputs(raw_path, rows_idx, state)
            trees = utils.combine_trees(utils.return_trees_JSON(state["harm"]["text"]),
                                        utils.return_trees_JSON(state["benefit"]["text"]))
            write_jsonl(add_slice_suffix(tree_file(args.variant, args.dataset, args.max_tokens), args.start, args.end),
                        [{**row, "harm_benefit_tree": tree,
                          "generation": {t: kept[t, i] for t in benchmark.REPORTERS}}
                         for i, row, tree in zip(rows_idx, rows, trees)])
        out_path.write_text(json.dumps(result, indent=2))
        print(f"[{name}] status={result['status']} elapsed={result['elapsed_s']:.0f}s -> {out_path}")
        ray.shutdown()


if __name__ == "__main__":
    arguments = arg_parser()
    with track_emissions(f"long_trees_{run_name(arguments)}"):
        main(arguments)
