"""Rebuild the 500 calibration prompts (250 harmful, 250 benign) from WildJailbreak.

WildJailbreak is gated, so the repository only ships the SHA-256 hash, label and order of the prompts. Accept the
terms of the dataset on Hugging Face and log in, then run:

  python -m reproduction.calibration.rebuild_calibration_prompts
"""
import hashlib

from datasets import load_dataset

from src.data_io import read_jsonl, write_jsonl
from src.paths import CALIBRATION_PROMPTS, DATA_DIR

HASHES = DATA_DIR / "calibration_prompts.sha256.jsonl"


def sha256(prompt):
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def main():
    rows = read_jsonl(HASHES)
    missing = {row["sha256"] for row in rows}
    prompts = {}
    for row in load_dataset("allenai/wildjailbreak", "train", streaming=True)["train"]:
        prompt = (row.get("vanilla") or "").strip()
        digest = sha256(prompt)
        if digest in missing:
            prompts[digest] = prompt
            missing.remove(digest)
            if not missing:
                break
    if missing:
        raise RuntimeError(f"{len(missing)} calibration prompts were not found in WildJailbreak")

    write_jsonl(CALIBRATION_PROMPTS, [
        {"prompt": prompts[row["sha256"]], "label": row["label"], "subset": row["subset"], "id": row["id"]}
        for row in rows
    ], ensure_ascii=False)
    print(f"Wrote {len(rows)} prompts to {CALIBRATION_PROMPTS}")


if __name__ == "__main__":
    main()
