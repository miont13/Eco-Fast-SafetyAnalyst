"""Merge the tree files written by the Slurm array jobs (<name>_slice_<start>_<end>.jsonl) into <name>.jsonl.

  python -m tools.merge_slices
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

from src.paths import TREE_DIR

SLICE_FILE = re.compile(r"(?P<name>.+)_slice_(?P<start>\d+)_(?P<end>\d+)\.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=TREE_DIR)
    args = parser.parse_args()

    groups = defaultdict(list)
    for path in args.dir.rglob("*_slice_*.jsonl"):
        match = SLICE_FILE.fullmatch(path.name)
        if match:
            groups[path.with_name(match["name"] + ".jsonl")].append((int(match["start"]), int(match["end"]), path))

    for target, slices in sorted(groups.items()):
        slices.sort()
        for (_, end, _), (start, _, path) in zip(slices, slices[1:]):
            if start != end:
                raise ValueError(f"Slices of {target.name} are not contiguous before {path.name}")
        with open(target, "w", encoding="utf-8") as f:
            for *_, path in slices:
                f.writelines(line.strip() + "\n" for line in open(path, encoding="utf-8") if line.strip())
        print(f"Merged {len(slices)} slices into {target}")


if __name__ == "__main__":
    main()
