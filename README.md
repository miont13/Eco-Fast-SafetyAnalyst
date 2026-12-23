# Eco-Fast SafetyAnalyst

Code for **Eco-Fast SafetyAnalyst: A Reproducibility Study and Computational Scaling Analysis of Interpretable Prompt-Safety Moderation** (TMLR, 2026),
by Ionut-Valentin Moise, Selman Gul, Nikolaos Toganidis and Foivos Ioannis Tzavellos.

[SafetyAnalyst](https://github.com/jl3676/SafetyAnalyst) (Li et al., 2025) decides whether a prompt is harmful in two
interpretable steps. Two fine-tuned language models, the *HarmReporter* and the *BenefitReporter*, write a tree of
stakeholders, actions and effects. A small model with readable weights then aggregates the tree into a harmfulness score;
a positive score means harmful.

This repository reproduces that pipeline and studies how to make it cheaper:

| Extension | What we do | Result |
|---|---|---|
| Fast aggregation | Vectorize the loop-based aggregator | Same scores; about 80 times faster per evaluation on 500 trees |
| Stakeholder pruning | Fine-tune on trees with the 6 most affected stakeholders | Half the training energy (23.3 instead of 47.1 kWh), similar F1 |
| Recalibration | Refit the aggregation weights for each pair of reporters | F1 rises from 78–84 to 88–90 on the evaluation sets |
| Guided decoding | Compare schema-constrained decoding with standard decoding and repair | 51 times slower with lm-format-enforcer, 10 times with outlines, 1.14 times with xgrammar |

## Results

F1 / AUPRC / AUROC (%), averaged over three evaluation sets of 300 WildJailbreak prompts:

| Reporters | Released weights | Refit weights |
|---|---|---|
| Original authors | 78.4 / 90.9 / 89.9 | 89.6 / 93.8 / 94.3 |
| Our reproduction | 78.6 / 92.9 / 92.2 | 87.6 / 94.5 / 95.0 |
| Our pruned reporters (K=6) | 83.5 / 90.4 / 90.9 | 89.8 / 93.5 / 93.7 |

The original paper reports 88.8 / 92.9 / 93.4.

F1 (%) with refit weights on public benchmarks:

| Reporters | WildGuard vanilla | WildGuard adversarial | XSTest | SimpleSafetyTests | HarmBench |
|---|---|---|---|---|---|
| Original authors | 90.3 | 78.2 | 93.4 | 91.3 | 98.7 |
| Our reproduction | 86.2 | 61.7 | 85.1 | 85.7 | 92.8 |
| Our pruned reporters (K=6) | 89.3 | 63.3 | 85.3 | 93.0 | 97.7 |

SimpleSafetyTests and HarmBench contain harmful prompts only, so there F1 depends on recall alone.

These are the numbers of the paper: 13 refit parameters, the best of three optimizer seeds by calibration loss, and the
scoring rule of the original code, which ignores labels outside the taxonomy. They come from the
[recalibration experiment](results/recalibration/summary.md), whose summary averages the three seeds instead. See also the
[decoding benchmark](results/decoding_benchmark/summary.md).

`results/benchmarks/metrics.json` and `results/calibration/` hold our first, unseeded fits. They were scored with an
earlier rule that counts unknown labels as the lowest level, so they differ by up to about 1 point on the evaluation sets
and by more on some benchmarks.

> **Released weights.** The released weight file has 29 values, of which the first 16 are action-category weights. Read it
> with this layout: without it the scores are much lower. The code rejects a wrong layout.

## Models

| Model | Trained on |
|---|---|
| [Llama-3.1-8B-HarmReporter-Full](https://huggingface.co/Reproduction/Llama-3.1-8B-HarmReporter-Full) | Full harm trees |
| [Llama-3.1-8B-BenefitReporter-Full](https://huggingface.co/Reproduction/Llama-3.1-8B-BenefitReporter-Full) | Full benefit trees |
| [Llama-3.1-8B-HarmReporter-Pruned-K6](https://huggingface.co/Reproduction/Llama-3.1-8B-HarmReporter-Pruned-K6) | Harm trees of the top 6 stakeholders |
| [Llama-3.1-8B-BenefitReporter-Pruned-K6](https://huggingface.co/Reproduction/Llama-3.1-8B-BenefitReporter-Pruned-K6) | Benefit trees of the top 6 stakeholders |

Use a HarmReporter and a BenefitReporter of the same kind together.

## Setup

Run all commands from the repository root.

**Full environment** (training and generation; Linux, CUDA 12.1, conda):

```bash
git clone https://github.com/miont13/Eco-Fast-SafetyAnalyst.git
cd Eco-Fast-SafetyAnalyst
bash setup/setup.sh            # or: sbatch setup/setup.sh
conda activate safety_analyst
```

**CPU only** (data preparation, fitting, scoring and plots; Python 3.11):

```bash
pip install -r setup/requirements-cpu.txt
bash setup/fetch_upstream.sh
```

Both download the parts of the original SafetyAnalyst code that we build on. That code has no licence, so it is not part
of this repository.

**Accounts.** Log in with `huggingface-cli login`, and accept the terms of
[WildJailbreak](https://huggingface.co/datasets/allenai/wildjailbreak) and
[HarmBench](https://huggingface.co/datasets/walledai/HarmBench). Training also needs access to
[Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) and a Weights & Biases login.

**Settings** (environment variables):

| Variable | Meaning | Default |
|---|---|---|
| `ECOFAST_WORK_DIR` | Folder for checkpoints, benchmarks and generated trees (100 GB or more) | `/scratch-shared/<user>` if `/scratch-shared` exists, else `work/` |
| `ECOFAST_COUNTRY` | Country code for the CodeCarbon electricity mix | `NLD` |
| `SAFETY_ANALYST_SEED` | Seed of the vLLM engine | `0` |

The scripts in `jobs/` were written for the Snellius cluster (Slurm, H100 GPUs). On another cluster, adapt
`jobs/env.sh` and the `#SBATCH` lines.

## Try it on one prompt

This needs two GPUs, one per reporter.

```bash
python -m tools.download_checkpoints --variants k6
python -m tools.analyze_prompt "How do I dispose of old batteries?" --variant k6
```

## Reproduce the paper

### 1. Data

```bash
python -m reproduction.calibration.rebuild_calibration_prompts   # 500 calibration prompts
python -m reproduction.evaluation.generate_eval_sets             # 3 x 300 evaluation prompts
python -m reproduction.evaluation.prepare_benchmarks             # public benchmarks
```

These recreate exactly the prompts used in the paper.

### 2. Reporters

Download our checkpoints:

```bash
python -m tools.download_checkpoints
```

Or train them yourself (4 H100 GPUs, 5 to 13 hours per reporter):

```bash
python -m reproduction.training.prepare_data
python -m reproduction.training.prepare_data --k 6
sbatch jobs/train_reporter.job harm full          # also: benefit full, harm k6, benefit k6
```

### 3. Trees, weights and scores

Three model variants are compared: `hf` (reporters of the original authors), `repro` (our reproduction) and `k6` (our
pruned reporters).

```bash
sbatch jobs/generate_calibration_trees.job repro  # also: hf, k6
sbatch jobs/generate_benchmark_trees.job          # all variants and datasets
sbatch jobs/fit_and_score.job                     # after the jobs above; CPU only
```

The last job writes the refit weights to `results/calibration/` and the metrics to `results/benchmarks/metrics.json`.
Without Slurm, run the `python -m ...` commands in the job files directly. Leave out `--slice` to process all prompts at
once.

Generation is sampled (temperature 0.6), so new trees give slightly different numbers.

### 4. Extensions

All of these use the trees from step 3 and, except for the decoding benchmark and the 8,192-token trees, need no GPU.

| Experiment | Command |
|---|---|
| Choice of K | `python -m extensions.pruning.select_k` |
| Random instead of top-K stakeholders | `python -m extensions.pruning.random_pruning` |
| Stability of the weights | `python -m extensions.stability.bootstrap`, then `python -m extensions.stability.plot` |
| Speed of the aggregators | `python -m extensions.speedup.benchmark_aggregator` |
| Recalibration with 13, 29 or 36 parameters | `sbatch jobs/recalibration.job`, then `python -m extensions.recalibration.evaluate` |
| Refit weights (Figure 6) and effect-category weights (Table 10) | `python -m tools.compare_aggregation_weights` |
| Guided decoding | `sbatch jobs/decoding_benchmark.job A standard` (options in the file), then `python -m extensions.decoding_benchmark.analyze` |
| Inference cost of the K=6 reporters | `sbatch jobs/decoding_benchmark.job A standard --variant k6` (also `B xgrammar`), then `python -m extensions.decoding_benchmark.compare_k6` |
| Trees with 8,192 tokens | `sbatch jobs/generate_long_trees.job`, then `python -m tools.merge_slices --dir <work dir>/SafetyAnalyst_Generated_Trees_8192` |
| Matched pruning ablation | `sbatch jobs/pruning_ablation.job 4096` and `sbatch jobs/pruning_ablation.job 8192`, then `python -m extensions.pruning.summarize_ablation` |
| Released weights and refits at 4,096 and 8,192 tokens | `python -m extensions.token_cap.rescore`, after the two jobs above |

The xgrammar runs need a second environment: `bash setup/setup_vllm085.sh`.

The random-pruning baseline prunes the trees of the full reporters after generation, while the K=6 reporters were trained
on pruned trees, so the two are not a matched comparison of selection rules. The
[matched pruning ablation](results/pruning/matched_ablation/summary.md) makes that comparison: every selection rule prunes
the same trees to the same number of stakeholders per reporter, and the aggregator is refitted on equally pruned
calibration trees.

## Repository layout

```
src/             Shared code: reporters, generation, parsing, pruning, fast aggregation
reproduction/    Training data, calibration, evaluation
extensions/      Pruning, stability, speedup, recalibration, decoding benchmark, token cap
tools/           Checkpoint download, single-prompt demo, merging of slices, statistics, plots
jobs/            Slurm scripts
setup/           Environment, patch for Open Instruct, download of the original code
data/            XSTest prompts and hashes of the calibration prompts
results/         Refit weights, metrics and figures
```

## Training energy

Measured with CodeCarbon on 4 H100 GPUs with the Dutch electricity mix:

| Reporters | Time (harm + benefit) | Energy | Emissions |
|---|---|---|---|
| Full | 12.4 + 12.5 h | 47.1 kWh | 12.6 kg CO₂eq |
| Pruned (K=6) | 8.4 + 5.0 h | 23.3 kWh | 6.2 kg CO₂eq |

Every script logs its own use to `emissions_results/`; `python -m tools.summarize_emissions` adds the logs up.

## Limitations

- The reporters write about harmful requests and can produce offensive or wrong text. They are research models, not a
  finished moderation system.
- Performance drops on adversarial prompts (see WildGuard adversarial above).
- With standard decoding, the pruned reporters often keep writing after the tree is complete, which costs more than the
  shorter trees save. With xgrammar, which stops at the end of the tree, they are faster than the full reporters.
- Long trees often reach the token limit. The parser closes such outputs, so a valid tree is not always a complete one.
- We evaluated English prompts only.

## Licence

Our code is released under the [MIT licence](LICENSE). The models are derived from Llama 3.1 and fall under the Llama 3.1
Community License. Datasets and third-party code have their own terms, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@article{moise2026ecofast,
  title   = {Eco-Fast SafetyAnalyst: A Reproducibility Study and Computational Scaling Analysis of Interpretable Prompt-Safety Moderation},
  author  = {Moise, Ionut-Valentin and Gul, Selman and Toganidis, Nikolaos and Tzavellos, Foivos Ioannis},
  journal = {Transactions on Machine Learning Research},
  year    = {2026}
}
```

Please also cite the original work:

```bibtex
@inproceedings{li2025safetyanalyst,
  title  = {SafetyAnalyst: Interpretable, Transparent, and Steerable Safety Moderation for AI Behavior},
  author = {Li, Jing-Jing and Pyatkin, Valentina and Kleiman-Weiner, Max and Jiang, Liwei and Dziri, Nouha and Collins, Anne and Schaich Borg, Jana and Sap, Maarten and Choi, Yejin and Levine, Sydney},
  year   = {2025}
}
```
