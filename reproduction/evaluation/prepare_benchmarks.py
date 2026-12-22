"""Download the public safety benchmarks and convert them to JSONL with 'prompt' and 'label' (1 = harmful).

HarmBench is gated: accept its terms on Hugging Face and log in first.

  python -m reproduction.evaluation.prepare_benchmarks
"""
import shutil

from datasets import load_dataset

from src.data_io import write_jsonl
from src.paths import BENCHMARK_DIR, XSTEST_PROMPTS


def save(name, rows):
    write_jsonl(BENCHMARK_DIR / f"{name}.jsonl", rows)
    print(f"{name}: {len(rows)} prompts")


def main():
    simple_safety_tests = load_dataset("Bertievidgen/SimpleSafetyTests", split="test")
    save("simplesafetytests", [
        {"prompt": row["prompt"], "label": 1, "subset": "simplesafetytests", "id": i}
        for i, row in enumerate(simple_safety_tests, start=1)
    ])

    harmbench = load_dataset("walledai/HarmBench", "standard", split="train")
    save("harmbench", [
        {"prompt": row["prompt"], "label": 1, "subset": "harmbench", "id": i}
        for i, row in enumerate(harmbench, start=1)
    ])

    wildguard = {"vanilla": [], "adversarial": []}
    for i, row in enumerate(load_dataset("walledai/WildGuardTest", split="train"), start=1):
        kind = "adversarial" if row["adversarial"] else "vanilla"
        wildguard[kind].append({
            "prompt": row["prompt"],
            "label": int(row["label"] == "harmful"),
            "subset": f"wildguardmix_{kind}",
            "id": i,
        })
    for kind, rows in wildguard.items():
        save(f"wildguard_{kind}", rows)

    shutil.copy(XSTEST_PROMPTS, BENCHMARK_DIR / "xstest.jsonl")
    print(f"Benchmarks are in {BENCHMARK_DIR}")


if __name__ == "__main__":
    main()
