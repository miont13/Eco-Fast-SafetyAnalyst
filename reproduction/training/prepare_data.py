"""Build the fine-tuning files of the harm and benefit reporters from SafetyAnalystData.

  python -m reproduction.training.prepare_data          # full trees
  python -m reproduction.training.prepare_data --k 6    # Top-6 stakeholders and the matching prompt
"""
import argparse
import json

from datasets import load_dataset
from tqdm import tqdm

from src.data_io import write_jsonl
from src.paths import FINE_TUNING_DIR
from src.pruning import keep_top_k
from src.tracking import track_emissions
from src.utils import format_prompt, return_trees_JSON

TREE_KEYS = {"harm": "harms", "benefit": "benefits"}


def to_conversation(row, reporter, k=None):
    """One training example in the Open Instruct chat format, or None if the reporter's tree is empty."""
    key = TREE_KEYS[reporter]
    tree = return_trees_JSON([row["harm-benefit tree"]])[0]
    if k is not None:
        tree = keep_top_k(tree, k)
    target = [{"stakeholder": s["stakeholder"], key: s[key]} for s in tree if s.get(key)]
    if not target:
        return None
    # The tokenizer adds its own assistant header
    prompt = format_prompt(row["prompt"], reporter, k=k).replace("\n<|assistant|>\n", "")
    return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": json.dumps(target)}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=None, help="Keep only the Top-K stakeholders of every tree")
    args = parser.parse_args()

    dataset = load_dataset("jl3676/SafetyAnalystData", split="train")
    examples = {"harm": [], "benefit": []}
    for row in tqdm(dataset, desc="Formatting"):
        for reporter, rows in examples.items():
            example = to_conversation(row, reporter, args.k)
            if example:
                rows.append(example)

    suffix = f"_k{args.k}" if args.k else ""
    for reporter, rows in examples.items():
        path = FINE_TUNING_DIR / f"{reporter}_data{suffix}.jsonl"
        write_jsonl(path, rows)
        print(f"Wrote {len(rows)} examples to {path}")


if __name__ == "__main__":
    with track_emissions("prepare_training_data"):
        main()
