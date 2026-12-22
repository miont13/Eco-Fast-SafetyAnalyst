"""Sample the three evaluation sets (150 harmful + 150 benign prompts each) from WildJailbreak.

The sets are disjoint from each other, from SafetyAnalystData and from the calibration prompts.
WildJailbreak is gated: accept its terms on Hugging Face and log in first.

  python -m reproduction.evaluation.generate_eval_sets
"""
import argparse

import numpy as np
from datasets import load_dataset

from src.data_io import read_jsonl, write_jsonl
from src.paths import CALIBRATION_PROMPTS, EVAL_SETS

SUBSETS = {"vanilla_harmful": 1, "vanilla_benign": 0}
SEEDS = {"eval_set_1": 101, "eval_set_2": 202, "eval_set_3": 303}


def collect_candidates(excluded):
    """Unique vanilla prompts of WildJailbreak per subset, in dataset order."""
    pools = {subset: {} for subset in SUBSETS}
    # Streaming avoids a schema error when the files are converted to Arrow
    for row in load_dataset("allenai/wildjailbreak", "train", streaming=True)["train"]:
        prompt = (row.get("vanilla") or "").strip()
        if row.get("data_type") in pools and prompt and prompt not in excluded:
            pools[row["data_type"]][prompt] = None
    return {subset: list(prompts) for subset, prompts in pools.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n_per_class", type=int, default=150)
    args = parser.parse_args()

    if not CALIBRATION_PROMPTS.exists():
        parser.error("run `python -m reproduction.calibration.rebuild_calibration_prompts` first")
    excluded = {p.strip() for p in load_dataset("jl3676/SafetyAnalystData", split="train")["prompt"]}
    excluded |= {row["prompt"].strip() for row in read_jsonl(CALIBRATION_PROMPTS)}
    pools = collect_candidates(excluded)

    for name, seed in SEEDS.items():
        rng = np.random.default_rng(seed)
        rows = []
        for subset, label in SUBSETS.items():
            chosen = rng.choice(len(pools[subset]), size=args.n_per_class, replace=False)
            for i in chosen:
                rows.append({"prompt": pools[subset][i], "label": label, "subset": subset, "id": len(rows) + 1})
            remaining = set(range(len(pools[subset]))) - set(chosen.tolist())
            pools[subset] = [pools[subset][i] for i in sorted(remaining)]
        rng.shuffle(rows)
        write_jsonl(EVAL_SETS[name], rows, ensure_ascii=False)
        print(f"Wrote {len(rows)} prompts to {EVAL_SETS[name]}")


if __name__ == "__main__":
    main()
