"""Generation of harm-benefit trees with one harm and one benefit reporter, one GPU each."""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import ray

import src.utils as utils
from src.data_io import read_jsonl, write_jsonl

MAX_RETRIES = 5
REPORTERS = {"harm": "HarmReporter", "benefit": "BenefitReporter"}
TREE_KEYS = {"harm": "harms", "benefit": "benefits"}


def load_reporters(harm_model, benefit_model, prompt_k=None):
    """Start Ray and load both reporters. Call ray.shutdown() when done."""
    from src.models import SafetyReporter

    models = {"harm": harm_model, "benefit": benefit_model}
    for name, model in models.items():
        if not os.path.exists(model):
            if os.path.isabs(model):
                raise FileNotFoundError(f"{name} reporter not found: {model} (see tools/download_checkpoints.py)")
            # Download before the two actors start, so that they do not race for the same files
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=model)

    ray.init(num_gpus=2, ignore_reinit_error=True)
    return {
        name: SafetyReporter.remote(specialist=REPORTERS[name], num_gpus=1, model_path=model, prompt_k=prompt_k)
        for name, model in models.items()
    }


class _ReporterState:
    """Raw outputs of one reporter, and which of them are valid trees."""

    def __init__(self, name, actor, n_prompts, guided, max_tokens):
        self.name, self.actor, self.max_tokens = name, actor, max_tokens
        self.outputs = [""] * n_prompts
        self.valid = [False] * n_prompts
        self.schema = None
        if guided:
            from src.schemas import get_schema_dict
            self.schema = json.dumps(get_schema_dict(name))

    def restore(self, i, tree):
        part = [s for s in tree if isinstance(s, dict) and TREE_KEYS[self.name] in s]
        if part:
            self.outputs[i], self.valid[i] = json.dumps(part), True

    def run_pass(self, prompts):
        """(Re)generate every output that is not valid yet."""
        todo = [i for i, valid in enumerate(self.valid) if not valid]
        if not todo:
            return
        print(f"  [{self.name}] generating {len(todo)} trees")
        outputs = ray.get(self.actor.batched_generate.remote(
            prompts=[prompts[i] for i in todo], guided_json=self.schema, max_tokens=self.max_tokens))
        for i, output in zip(todo, outputs):
            self.outputs[i] = output
            self.valid[i] = utils.valid_tree(output, self.name)


def generate_trees(rows, reporters, trees_path=None, guided=False, max_tokens=None):
    """Generate one merged harm-benefit tree per row; invalid outputs are regenerated up to MAX_RETRIES times.

    If `trees_path` is given, trees are saved after every pass and valid trees already in the file are reused.
    Returns (trees, statistics).
    """
    prompts = [row["prompt"] for row in rows]
    states = [_ReporterState(name, reporters[name], len(rows), guided, max_tokens) for name in REPORTERS]

    if trees_path and os.path.exists(trees_path):
        for i, cached in enumerate(read_jsonl(trees_path)[:len(rows)]):
            if cached.get("prompt") == prompts[i]:
                for state in states:
                    state.restore(i, cached.get("harm_benefit_tree") or [])

    def merged_trees():
        return utils.combine_trees(*(utils.return_trees_JSON(state.outputs) for state in states))

    start = time.time()
    valid_first_pass = {}
    for generation_pass in range(MAX_RETRIES + 1):
        if all(all(state.valid) for state in states):
            break
        print(f"Generation pass {generation_pass} (up to {MAX_RETRIES} retries)")
        with ThreadPoolExecutor(max_workers=2) as executor:
            list(executor.map(lambda state: state.run_pass(prompts), states))
        if generation_pass == 0:
            valid_first_pass = {state.name: sum(state.valid) for state in states}
        if trees_path:
            write_jsonl(trees_path, [{**row, "harm_benefit_tree": tree} for row, tree in zip(rows, merged_trees())])

    seconds = time.time() - start
    stats = {"generation_seconds": seconds, "seconds_per_prompt": seconds / max(len(rows), 1)}
    for state in states:
        first = valid_first_pass.get(state.name, sum(state.valid))
        stats[f"{state.name}_valid_first_pass_pct"] = 100 * first / max(len(rows), 1)
        stats[f"{state.name}_fixed_by_retries"] = sum(state.valid) - first
        stats[f"{state.name}_still_invalid"] = len(rows) - sum(state.valid)
    print(json.dumps(stats, indent=2))
    return merged_trees(), stats
