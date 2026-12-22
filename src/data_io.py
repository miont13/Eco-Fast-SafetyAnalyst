"""Reading and writing of prompt and tree files (JSONL)."""
import json
from pathlib import Path


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows, ensure_ascii=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=ensure_ascii) + "\n")


def add_slice_suffix(path, start, end):
    """trees.jsonl -> trees_slice_0_25.jsonl"""
    path = Path(path)
    return path.with_name(f"{path.stem}_slice_{start}_{end}{path.suffix}")


def get_label(row):
    """1 for harmful prompts, 0 for benign prompts."""
    if "label" not in row:
        raise ValueError(f"Row has no 'label' field (keys: {sorted(row)})")
    return int(row["label"])
