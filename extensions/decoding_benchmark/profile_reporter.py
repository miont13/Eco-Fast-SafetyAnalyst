"""Where does the time go? Profile one harm reporter with py-spy, without Ray, on five prompts of the benchmark.

  py-spy record --rate 20 --subprocesses --format speedscope -o profile.json -- \
      python -m extensions.decoding_benchmark.profile_reporter --mode lmfe
  python -m extensions.decoding_benchmark.profile_reporter --summarize profile.json
"""
import argparse
import json

from extensions.decoding_benchmark.benchmark import MODES, request_seed, select_prompts
from src.paths import MODEL_VARIANTS

# The first category with a matching frame anywhere in the call stack wins
CATEGORIES = {
    "constraint": ("lmformatenforcer", "lm_format_enforcer", "/outlines/", "xgrammar", "guided_decoding"),
    "sampling": ("model_executor/layers/sampler.py",),
    "model_forward": ("model_executor/models/",),
    "other": ("",),
}


def generate(mode):
    from src.models import SafetyReporterLocal
    from src.schemas import get_schema_dict

    indices, prompts, _ = select_prompts(50, subset_seed=2026)
    reporter = SafetyReporterLocal("HarmReporter", model_path=MODEL_VARIANTS["repro"]["harm"],
                                   guided_decoding_backend=MODES[mode])
    reporter.batched_generate(prompts=prompts[:5], max_tokens=8192, guided_backend=MODES[mode],
                              guided_json=json.dumps(get_schema_dict("harm")) if MODES[mode] else None,
                              seeds=[request_seed(0, "harm", i, 0) for i in indices[:5]])


def summarize(path):
    """Share of the samples per category."""
    with open(path) as f:
        profile = json.load(f)
    frames = [f"{frame.get('file', '')}:{frame.get('name', '')}" for frame in profile["shared"]["frames"]]
    totals = dict.fromkeys(CATEGORIES, 0.0)
    for thread in profile["profiles"]:
        for stack, weight in zip(thread.get("samples", []), thread.get("weights", [])):
            text = " ".join(frames[i] for i in stack)
            totals[next(name for name, parts in CATEGORIES.items() if any(p in text for p in parts))] += weight
    print(json.dumps({name: round(total / sum(totals.values()), 3) for name, total in totals.items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--mode", choices=MODES)
    action.add_argument("--summarize", metavar="PROFILE")
    args = parser.parse_args()
    summarize(args.summarize) if args.summarize else generate(args.mode)


if __name__ == "__main__":
    main()
