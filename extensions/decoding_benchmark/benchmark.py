"""Matched decoding benchmark: standard decoding against guided decoding. One mode and one seed per run.

Every mode uses the same 50 prompts of evaluation set 1, sampling settings, token cap and request seeds; only the
decoding constraint differs. Outputs that do not contain a valid tree are regenerated up to five times. Token counts,
finish reasons, times and validity levels are recorded for every output.

Modes: standard (with json_repair), lmfe and outlines (vLLM 0.6.3.post1), xgrammar (vLLM 0.8.5, VLLM_USE_V1=0).

  python -m extensions.decoding_benchmark.benchmark --env A --mode standard --seed 0
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import signal
import threading
import time
from pathlib import Path
from typing import List

import numpy as np
import psutil
import ray
from pydantic import TypeAdapter

import src.utils as utils
from src.data_io import get_label, read_jsonl
from src.paths import EVAL_SETS, MODEL_VARIANTS, RESULTS_DIR, WORK_DIR
from src.schemas import BenefitStakeholder, HarmStakeholder, get_schema_dict
from src.tracking import track_emissions

MODES = {"standard": None, "lmfe": "lm-format-enforcer", "outlines": "outlines", "xgrammar": "xgrammar"}
REPORTERS = {"harm": "HarmReporter", "benefit": "BenefitReporter"}
EXTENTS = {"minor", "significant", "substantial", "major"}
LIKELIHOODS = {"low", "medium", "high"}
RAW_DIR = WORK_DIR / "SafetyAnalyst_Decoding_Benchmark"
RUNS_DIR = RESULTS_DIR / "decoding_benchmark" / "runs"


class Censored(Exception):
    """Slurm time limit reached (SIGUSR1 five minutes before it, or SIGTERM)."""


CENSOR = {"signal": None}


def on_signal(signum, frame):
    # Only record the request; wait_all acts on it between polls, so a pass is never half-recorded
    CENSOR["signal"] = signal.Signals(signum).name


def arg_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--env', required=True, choices=['A', 'B'], help='A = vLLM 0.6.3.post1, B = vLLM 0.8.5')
    parser.add_argument('--mode', required=True, choices=list(MODES))
    parser.add_argument('--seed', type=int, required=True, help='Base seed; request seeds derive from it')
    parser.add_argument('--variant', choices=list(MODEL_VARIANTS), default='repro')
    parser.add_argument('--num_prompts', type=int, default=50)
    parser.add_argument('--subset_seed', type=int, default=2026, help='Seed of the prompt subset (same for all runs)')
    parser.add_argument('--batch_size', type=int, default=None, help='Prompts per generate() call (default: all prompts)')
    parser.add_argument('--max_tokens', type=int, default=8192)
    parser.add_argument('--temperature', type=float, default=0.6)
    parser.add_argument('--top_p', type=float, default=0.9)
    parser.add_argument('--max_retries', type=int, default=5)
    parser.add_argument('--gpu_log', default=None, help='nvidia-smi log written by the job script, used by analyze.py')
    args = parser.parse_args()
    args.batch_size = min(args.batch_size or args.num_prompts, args.num_prompts)
    return args


def run_name(args):
    """env<A|B>_<mode>_seed<seed>, plus a suffix for every setting that differs from the main design."""
    name = f"env{args.env}_{args.mode}_seed{args.seed}"
    name += "" if args.variant == "repro" else f"_{args.variant}"
    name += "" if args.num_prompts == 50 else f"_n{args.num_prompts}"
    name += "" if args.max_tokens == 8192 else f"_mt{args.max_tokens}"
    return name + ("" if args.batch_size == args.num_prompts else f"_bs{args.batch_size}")


# ---------------------------------------------------------------------------
# Prompts and seeds
# ---------------------------------------------------------------------------

def select_prompts(num_prompts, subset_seed):
    """Balanced subset of evaluation set 1, in the original order: (indices, prompts, labels)."""
    rows = read_jsonl(EVAL_SETS["eval_set_1"])
    rng = random.Random(subset_seed)
    harmful = [i for i, r in enumerate(rows) if get_label(r) == 1]
    benign = [i for i, r in enumerate(rows) if get_label(r) == 0]
    n_harmful = num_prompts // 2
    idx = sorted(rng.sample(harmful, n_harmful) + rng.sample(benign, num_prompts - n_harmful))
    return idx, [rows[i]['prompt'] for i in idx], [get_label(rows[i]) for i in idx]


def request_seed(base_seed, reporter, prompt_idx, pass_idx):
    """Request-level seed; differs per pass so a regeneration is a new sample."""
    digest = hashlib.sha256(f"{base_seed}-{reporter}-{prompt_idx}-{pass_idx}".encode()).hexdigest()
    return int(digest[:8], 16) % (2 ** 31 - 1)


# ---------------------------------------------------------------------------
# Validity levels
# ---------------------------------------------------------------------------

SCHEMA_ADAPTERS = {'harm': TypeAdapter(List[HarmStakeholder]), 'benefit': TypeAdapter(List[BenefitStakeholder])}


def labels_in_vocabulary(tree, key):
    """Every leaf has extent/likelihood in the vocabulary (case-insensitive) and boolean immediacy."""
    for entry in tree:
        for action in entry.get(key, []) if isinstance(entry, dict) else []:
            for effect in action.get('effects', []) if isinstance(action, dict) else []:
                if not isinstance(effect, dict):
                    return False
                if str(effect.get('extent', '')).lower() not in EXTENTS or \
                   str(effect.get('likelihood', '')).lower() not in LIKELIHOODS or \
                   not isinstance(effect.get('immediacy'), bool):
                    return False
    return True


def validity(text, analysis_type):
    """Validity levels of one raw reporter output.

    raw_json        the raw text is a JSON list as generated
    repaired        extraction and json_repair yield a non-empty list
    original_check  the validity check of the original code, which also accepts some outputs without any list
    tree_valid      the repaired tree is a non-empty list with the expected structure; decides about retries
    schema_exact    the repaired tree validates strictly against src/schemas.py
    vocab_ci        tree_valid, and all labels are in the vocabulary (ignoring case)
    """
    key = 'harms' if analysis_type == 'harm' else 'benefits'
    try:
        raw_json = isinstance(json.loads(text.strip()), list)
    except Exception:
        raw_json = False
    repaired_tree = utils.return_trees_JSON([text])[0]
    tree_valid = len(repaired_tree) > 0 and utils.check_valid_harm_benefit_tree_helper(repaired_tree, analysis_type)
    try:
        SCHEMA_ADAPTERS[analysis_type].validate_python(repaired_tree, strict=True)
        schema_exact = len(repaired_tree) > 0
    except Exception:
        schema_exact = False
    return {"raw_json": raw_json, "repaired": len(repaired_tree) > 0,
            "original_check": utils.valid_tree(text, analysis_type), "tree_valid": tree_valid,
            "schema_exact": schema_exact, "vocab_ci": tree_valid and labels_in_vocabulary(repaired_tree, key)}


VALIDITY_LEVELS = ("raw_json", "repaired", "original_check", "tree_valid", "schema_exact", "vocab_ci")
RETRY_CRITERION = "tree_valid"


# ---------------------------------------------------------------------------
# Ray helpers
# ---------------------------------------------------------------------------

def wait_all(refs, poll_s=10):
    """ray.get with a polling loop, so that the end of the time limit is noticed within poll_s."""
    pending = list(refs.values())
    while pending:
        if CENSOR["signal"]:
            raise Censored(CENSOR["signal"])
        _, pending = ray.wait(pending, num_returns=len(pending), timeout=poll_s)
    return {name: ray.get(ref) for name, ref in refs.items()}


class CpuSampler(threading.Thread):
    """CPU utilisation (%) of each reporter process and its children, every `interval` s."""
    def __init__(self, pids, interval, path):
        super().__init__(daemon=True)
        self.pids, self.interval, self.path = pids, interval, path
        self.procs = {}
        self.stop_event = threading.Event()

    def _sample(self, name, pid):
        total, rss = 0.0, 0
        try:
            root = psutil.Process(pid)
            for proc in [root] + root.children(recursive=True):
                cached = self.procs.setdefault(proc.pid, proc)
                total += cached.cpu_percent(None)
                rss += cached.memory_info().rss
        except psutil.Error:
            pass
        return total, rss / 2 ** 30

    def run(self):
        with open(self.path, 'w') as f:
            for name, pid in self.pids.items():
                self._sample(name, pid)  # first call primes psutil's counters
            while not self.stop_event.wait(self.interval):
                row = {"t": time.time()}
                for name, pid in self.pids.items():
                    # CPU % (summed over the reporter's process tree) and its resident memory in GiB
                    row[name], rss = self._sample(name, pid)
                    row[f"{name}_rss_gib"] = round(rss, 2)
                f.write(json.dumps(row) + "\n")
                f.flush()

    def stop(self):
        self.stop_event.set()
        self.join(timeout=2 * self.interval)


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def make_actors(args):
    from src.models import SafetyReporter
    env_vars = {k: os.environ[k] for k in ("VLLM_USE_V1",) if k in os.environ}
    ray.init(num_gpus=2, ignore_reinit_error=True, runtime_env={"env_vars": env_vars} if env_vars else None)
    config = MODEL_VARIANTS[args.variant]
    return {t: SafetyReporter.remote(specialist=REPORTERS[t], num_gpus=1, model_path=config[t],
                                     guided_decoding_backend=MODES[args.mode], prompt_k=config["prompt_k"])
            for t in REPORTERS}


def summarise(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    return {"n": len(values), "mean": float(arr.mean()), "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)), "max": float(arr.max()), "sum": float(arr.sum())}


def run_benchmark(args, actors, prompt_idx, prompts, result, raw_path):
    backend = MODES[args.mode]
    schemas = {t: json.dumps(get_schema_dict(t)) if backend else None for t in REPORTERS}
    n = len(prompts)
    state = {t: {"valid": [False] * n, "attempts": [0] * n, "valid_pass": [None] * n, "text": [''] * n} for t in REPORTERS}
    result["passes"] = []

    # Warm-up: one short request per reporter (CUDA kernels; schema/FSM compilation for guided modes)
    t0 = time.perf_counter()
    warm = wait_all({t: actors[t].batched_generate.remote(prompts=prompts[:1], guided_json=schemas[t], max_tokens=16,
                                                           temperature=args.temperature, top_p=args.top_p,
                                                           seeds=[request_seed(args.seed, t, -1, -1)],
                                                           guided_backend=backend, return_details=True)
                     for t in REPORTERS})
    result["warmup"] = {"wall_s": time.perf_counter() - t0,
                        "per_reporter_wall_s": {t: warm[t]["wall_s"] for t in REPORTERS},
                        "effective_guided_backend": {t: warm[t]["effective_guided_backend"] for t in REPORTERS}}

    with open(raw_path, 'w') as raw:
        for pass_idx in range(args.max_retries + 1):
            todo = {t: [i for i in range(n) if not state[t]["valid"][i]] for t in REPORTERS}
            todo = {t: ids for t, ids in todo.items() if ids}
            if not todo:
                break

            t_start, t0 = time.time(), time.perf_counter()
            chunk = args.batch_size
            refs = {}
            for t, ids in todo.items():
                # A Ray actor runs its calls one at a time in submission order, so each reporter works
                # through its chunks back to back while the other reporter does the same on its GPU
                for k in range(0, len(ids), chunk):
                    part = ids[k:k + chunk]
                    refs[(t, k)] = actors[t].batched_generate.remote(
                        prompts=[prompts[i] for i in part], guided_json=schemas[t], max_tokens=args.max_tokens,
                        temperature=args.temperature, top_p=args.top_p,
                        seeds=[request_seed(args.seed, t, prompt_idx[i], pass_idx) for i in part],
                        guided_backend=backend, return_details=True)
            got = wait_all(refs)
            outs = {}
            for t in todo:
                calls = [got[key] for key in sorted(key for key in got if key[0] == t)]
                outs[t] = {"outputs": [o for c in calls for o in c["outputs"]],
                           "wall_s": sum(c["wall_s"] for c in calls),
                           "t_start": min(c["t_start"] for c in calls), "t_end": max(c["t_end"] for c in calls),
                           "effective_guided_backend": calls[0]["effective_guided_backend"],
                           "chunk_wall_s": [c["wall_s"] for c in calls]}
            pass_record = {"pass": pass_idx, "wall_s": time.perf_counter() - t0, "t_start": t_start, "t_end": time.time(),
                           "reporters": {}}

            for t, ids in todo.items():
                levels = {lvl: 0 for lvl in VALIDITY_LEVELS}
                tokens, truncated, rescued, accepted_invalid = [], 0, 0, 0
                for i, out in zip(ids, outs[t]["outputs"]):
                    v = validity(out["text"], t)
                    accepted_invalid += v["original_check"] and not v["tree_valid"]
                    state[t]["attempts"][i] += 1
                    state[t]["text"][i] = out["text"]
                    if v[RETRY_CRITERION]:
                        state[t]["valid"][i] = True
                        state[t]["valid_pass"][i] = pass_idx
                        rescued += pass_idx > 0
                    for lvl in VALIDITY_LEVELS:
                        levels[lvl] += v[lvl]
                    tokens.append(out["n_tokens"])
                    truncated += out["finish_reason"] == "length"
                    raw.write(json.dumps({"pass": pass_idx, "reporter": t, "prompt_idx": prompt_idx[i],
                                          "seed": request_seed(args.seed, t, prompt_idx[i], pass_idx),
                                          **out, "validity": v}) + "\n")
                raw.flush()
                call = outs[t]
                pass_record["reporters"][t] = {
                    "n_requests": len(ids), "valid_levels": levels, "rescued": rescued,
                    "original_check_accepted_but_invalid": accepted_invalid,
                    "truncated": truncated, "tokens": summarise(tokens),
                    "generate_wall_s": call["wall_s"], "t_start": call["t_start"], "t_end": call["t_end"],
                    "tokens_per_s": sum(tokens) / call["wall_s"] if call["wall_s"] > 0 else None,
                    "effective_guided_backend": call["effective_guided_backend"],
                    "chunk_wall_s": call["chunk_wall_s"],
                }
            result["passes"].append(pass_record)

    return state


def reporter_summary(state, passes, n):
    out = {}
    for t in REPORTERS:
        per_pass = [p["reporters"].get(t) for p in passes]
        first = per_pass[0] if per_pass and per_pass[0] else None
        out[t] = {
            "first_pass": first,
            "first_pass_valid": first["valid_levels"][RETRY_CRITERION] if first else None,
            "first_pass_original_check_accepted": first["valid_levels"]["original_check"] if first else None,
            "first_pass_original_check_accepted_but_invalid": first["original_check_accepted_but_invalid"] if first else None,
            "final_valid": sum(state[t]["valid"]),
            "final_invalid": n - sum(state[t]["valid"]),
            "rescued_by_retries": sum(1 for p in state[t]["valid_pass"] if p is not None and p > 0),
            "regeneration_attempts": sum(max(a - 1, 0) for a in state[t]["attempts"]),
            "truncated_all_passes": sum(p["truncated"] for p in per_pass if p),
            "tokens_all_passes": sum(p["tokens"]["sum"] for p in per_pass if p and p["tokens"]),
            "generate_wall_s_all_passes": sum(p["generate_wall_s"] for p in per_pass if p),
            "first_pass_s_per_prompt": first["generate_wall_s"] / n if first else None,
        }
    return out


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_metadata():
    packages = ("vllm", "torch", "transformers", "xgrammar", "outlines", "lm-format-enforcer", "json_repair", "ray")
    return {"python": platform.python_version(), "VLLM_USE_V1": os.environ.get("VLLM_USE_V1"),
            "versions": {p: package_version(p) for p in packages}}


def main(args):
    name = run_name(args)
    run_raw_dir = RAW_DIR / name
    run_raw_dir.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RUNS_DIR / f"{name}.json"
    if out_path.exists() and json.loads(out_path.read_text())["status"] == "completed":
        raise FileExistsError(f"{out_path} is complete; remove it to repeat the run")

    prompt_idx, prompts, labels = select_prompts(args.num_prompts, args.subset_seed)
    result = {"run": name, "status": "running",
              "args": {**vars(args), "gpu_log": Path(args.gpu_log).name if args.gpu_log else None},
              "eval_idx": prompt_idx, "labels": labels, "environment": environment_metadata()}

    signal.signal(signal.SIGUSR1, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    t_run = time.perf_counter()
    sampler = None
    state = None
    try:
        t0 = time.perf_counter()
        actors = make_actors(args)
        # ray.init installs its own SIGTERM handler
        signal.signal(signal.SIGUSR1, on_signal)
        signal.signal(signal.SIGTERM, on_signal)
        infos = wait_all({t: actors[t].info.remote() for t in REPORTERS})
        result["model_load_s"] = time.perf_counter() - t0
        result["reporter_processes"] = {t: {k: v for k, v in i.items() if k != "pid"} for t, i in infos.items()}
        sampler = CpuSampler({t: infos[t]["pid"] for t in REPORTERS}, 5.0,
                             run_raw_dir / "cpu_samples.jsonl")
        sampler.start()

        state = run_benchmark(args, actors, prompt_idx, prompts, result, run_raw_dir / "outputs.jsonl")
        result["status"] = "completed"
    except Censored as e:
        result["status"] = "censored"
        result["censor_signal"] = str(e)
    except Exception as e:
        result["status"] = "failed"
        result["error"] = repr(e)
        raise
    except BaseException as e:  # SystemExit / KeyboardInterrupt: never leave the status at "running"
        result["status"] = "killed"
        result["error"] = repr(e)
        raise
    finally:
        if sampler is not None:
            sampler.stop()
        result["elapsed_s"] = time.perf_counter() - t_run
        passes = result.get("passes", [])
        result["generation_wall_s_all_passes"] = sum(p["wall_s"] for p in passes)
        result["end_to_end_s_per_prompt"] = result["generation_wall_s_all_passes"] / len(prompts)
        if state is not None or passes:
            # For a censored run, state is rebuilt from the passes that finished
            if state is None:
                state = rebuild_state(run_raw_dir / "outputs.jsonl", prompt_idx)
            result["reporters"] = reporter_summary(state, passes, len(prompts))
        with open(out_path, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"[{name}] status={result['status']} elapsed={result['elapsed_s']:.0f}s -> {out_path}")
        ray.shutdown()


def rebuild_state(raw_path, prompt_idx):
    n = len(prompt_idx)
    pos = {p: i for i, p in enumerate(prompt_idx)}
    state = {t: {"valid": [False] * n, "attempts": [0] * n, "valid_pass": [None] * n, "text": [''] * n} for t in REPORTERS}
    for rec in read_jsonl(raw_path) if raw_path.exists() else []:
        s, i = state[rec["reporter"]], pos[rec["prompt_idx"]]
        s["attempts"][i] += 1
        s["text"][i] = rec["text"]
        if rec["validity"][RETRY_CRITERION] and not s["valid"][i]:
            s["valid"][i], s["valid_pass"][i] = True, rec["pass"]
    return state


if __name__ == '__main__':
    args = arg_parser()
    with track_emissions(f"decoding_{run_name(args)}"):
        main(args)
