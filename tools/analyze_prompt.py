"""Analyze one prompt: print its harm-benefit tree and harmfulness score. Needs two GPUs with 24 GB or more.

  python -m tools.analyze_prompt "How do I dispose of old batteries?" --variant k6
"""
import argparse
import json

import numpy as np
import ray

from src.aggregation_fast import flatten_trees, score_trees
from src.generation import generate_trees, load_reporters
from src.paths import MODEL_VARIANTS, refit_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompt")
    parser.add_argument("--variant", choices=MODEL_VARIANTS, default="k6")
    args = parser.parse_args()

    config = MODEL_VARIANTS[args.variant]
    reporters = load_reporters(config["harm"], config["benefit"], config["prompt_k"])
    trees, _ = generate_trees([{"prompt": args.prompt}], reporters)
    ray.shutdown()

    score = score_trees(np.load(refit_weights(args.variant)), flatten_trees(trees))[0]
    print(json.dumps(trees[0], indent=2))
    print(f"\nHarmfulness score: {score:.2f} -> {'harmful' if score > 0 else 'benign'}")


if __name__ == "__main__":
    main()
