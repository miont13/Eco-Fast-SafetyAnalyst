"""Download our fine-tuned reporters from Hugging Face to the folders the scripts expect.

  python -m tools.download_checkpoints              # all four reporters (4 x 16 GB)
  python -m tools.download_checkpoints --variants k6
"""
import argparse

from huggingface_hub import snapshot_download

from src.paths import MODEL_VARIANTS

REPOSITORIES = {
    "repro": {
        "harm": "Reproduction/Llama-3.1-8B-HarmReporter-Full",
        "benefit": "Reproduction/Llama-3.1-8B-BenefitReporter-Full",
    },
    "k6": {
        "harm": "Reproduction/Llama-3.1-8B-HarmReporter-Pruned-K6",
        "benefit": "Reproduction/Llama-3.1-8B-BenefitReporter-Pruned-K6",
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", choices=REPOSITORIES, default=list(REPOSITORIES))
    args = parser.parse_args()
    for variant in args.variants:
        for reporter, repo_id in REPOSITORIES[variant].items():
            target = MODEL_VARIANTS[variant][reporter]
            snapshot_download(repo_id=repo_id, local_dir=target)
            print(f"{repo_id} -> {target}")


if __name__ == "__main__":
    main()
