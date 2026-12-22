# Third-party code, data and models

The [MIT licence](LICENSE) covers the code written for this project. The material below has its own terms.

## Code

| Component | Licence | How it is used here |
|---|---|---|
| [SafetyAnalyst](https://github.com/jl3676/SafetyAnalyst) (Li et al., 2025), commit `21287d2` | No licence file | Not included. `setup/fetch_upstream.sh` downloads the prompt templates, parsing helpers, loop-based aggregator and released weights |
| [Open Instruct](https://github.com/allenai/open-instruct) (Ai2), commit `eeb67ce` | Apache 2.0, see [setup/LICENSE.open_instruct](setup/LICENSE.open_instruct) | `setup/setup.sh` clones it and applies our changes from `setup/open_instruct.patch` |

## Data

| Dataset | Licence | How it is used here |
|---|---|---|
| [SafetyAnalystData](https://huggingface.co/datasets/jl3676/SafetyAnalystData) | ODC-BY | Fine-tuning data, downloaded by the scripts |
| [WildJailbreak](https://huggingface.co/datasets/allenai/wildjailbreak) | ODC-BY, gated | Calibration and evaluation prompts, downloaded by the scripts. The repository contains only SHA-256 hashes, labels and order of the 500 calibration prompts |
| [WildGuardTest](https://huggingface.co/datasets/walledai/WildGuardTest) | ODC-BY | Benchmark, downloaded by the scripts |
| [XSTest](https://github.com/paul-rottger/xstest) (Röttger et al., 2024) | CC BY 4.0 | `data/xstest_300.jsonl` contains 300 of its prompts, converted to JSONL with a binary label |
| [HarmBench](https://huggingface.co/datasets/walledai/HarmBench) | MIT, gated | Benchmark, downloaded by the scripts |
| [SimpleSafetyTests](https://huggingface.co/datasets/Bertievidgen/SimpleSafetyTests) | CC BY 2.0 | Benchmark, downloaded by the scripts |

## Models

| Model | Licence |
|---|---|
| [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | Llama 3.1 Community License |
| [HarmReporter](https://huggingface.co/jl3676/HarmReporter) and [BenefitReporter](https://huggingface.co/jl3676/BenefitReporter) of the original authors | See their model pages |
| Our fine-tuned reporters | Llama 3.1 Community License. Built with Llama |
