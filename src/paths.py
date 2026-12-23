"""Locations used by every script. Override the work directory with ECOFAST_WORK_DIR."""
import getpass
import os
from pathlib import Path


def _default_work_dir():
    shared_scratch = Path("/scratch-shared")
    if shared_scratch.is_dir():
        return shared_scratch / getpass.getuser()
    return REPO_ROOT / "work"


REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = Path(os.environ.get("ECOFAST_WORK_DIR") or _default_work_dir())

# Large files, kept outside the repository
CHECKPOINT_DIR = WORK_DIR / "SafetyAnalyst_Output"
TREE_DIR = WORK_DIR / "SafetyAnalyst_Generated_Trees"
LONG_TREE_DIR = WORK_DIR / "SafetyAnalyst_Generated_Trees_8192"  # trees with a cap of 8,192 tokens, same layout
BENCHMARK_DIR = WORK_DIR / "SafetyAnalyst_Datasets"

# Files inside the repository
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
EMISSIONS_DIR = REPO_ROOT / "emissions_results"
FINE_TUNING_DIR = REPO_ROOT / "fine-tuning_data"

CALIBRATION_PROMPTS = DATA_DIR / "calibration_prompts.jsonl"
XSTEST_PROMPTS = DATA_DIR / "xstest_300.jsonl"
EVAL_SETS = {f"eval_set_{i}": DATA_DIR / "eval_sets" / f"eval_set_{i}.jsonl" for i in (1, 2, 3)}

# Aggregation weights released by the SafetyAnalyst authors (downloaded by setup/fetch_upstream.sh)
RELEASED_WEIGHTS = REPO_ROOT / "saved_params" / "SafetyReporter_both_wildjailbreak.npy"

# Reporter pairs that are compared throughout the paper. `prompt_k` selects the Top-K prompt template.
MODEL_VARIANTS = {
    "hf": {
        "label": "Authors' reporters",
        "harm": "jl3676/HarmReporter",
        "benefit": "jl3676/BenefitReporter",
        "prompt_k": None,
    },
    "repro": {
        "label": "Reproduction",
        "harm": str(CHECKPOINT_DIR / "HarmReporter_Full_merged"),
        "benefit": str(CHECKPOINT_DIR / "BenefitReporter_Full_merged"),
        "prompt_k": None,
    },
    "k6": {
        "label": "Pruned K=6",
        "harm": str(CHECKPOINT_DIR / "HarmReporter_Pruned_k6_merged"),
        "benefit": str(CHECKPOINT_DIR / "BenefitReporter_Pruned_k6_merged"),
        "prompt_k": 6,
    },
}


def calibration_trees(variant):
    return TREE_DIR / "calibration" / f"{variant}_500_trees.jsonl"


def benchmark_trees(variant, dataset):
    return TREE_DIR / "benchmarks" / f"{variant}_{dataset}_trees.jsonl"


def tree_file(variant, dataset, max_tokens=4096):
    """Trees of the calibration set ('calibration') or a test set, generated with a cap of 4,096 or 8,192 tokens."""
    root = {4096: TREE_DIR, 8192: LONG_TREE_DIR}[max_tokens]
    if dataset == "calibration":
        return root / "calibration" / f"{variant}_500_trees.jsonl"
    return root / "benchmarks" / f"{variant}_{dataset}_trees.jsonl"


def refit_weights(variant):
    """13-parameter weights refitted on the calibration trees of one model variant."""
    return RESULTS_DIR / "calibration" / f"fitted_params_{variant}.npy"


def benchmark_prompts(dataset):
    return EVAL_SETS.get(dataset, BENCHMARK_DIR / f"{dataset}.jsonl")
