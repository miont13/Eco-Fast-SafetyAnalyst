#!/bin/bash
#SBATCH --job-name=setup
#SBATCH --partition=genoa
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=runs_out_err/%x_%j.out
# Creates the conda environment `safety_analyst` and downloads the third-party code.
# Run from the repository root: `bash setup/setup.sh` or `sbatch setup/setup.sh`.
set -e

if command -v module >/dev/null; then
    module purge
    module load 2023
    module load Anaconda3/2023.07-2
    module load CUDA/12.1.1
fi
export PYTHONNOUSERSITE=1
export PIP_NO_CACHE_DIR=1

echo "=== Conda environment ==="
conda create -n safety_analyst python=3.11 -y
source activate safety_analyst

echo "=== PyTorch 2.4 and Flash Attention ==="
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install --no-build-isolation \
    https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl

echo "=== Python packages ==="
pip install -r setup/requirements.txt
# ai2-olmo-core would replace torch if its dependencies were installed
pip install ai2-olmo-core --no-deps
pip install tokenizers==0.20.3 --force-reinstall --no-deps

echo "=== torch.distributed.tensor for ai2-olmo-core ==="
cp setup/torch_tensor_init.py \
    "$(python -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'distributed', 'tensor', '__init__.py'))")"

echo "=== Original SafetyAnalyst files ==="
bash setup/fetch_upstream.sh

echo "=== Open Instruct ==="
OPEN_INSTRUCT_COMMIT=eeb67ce2916f06bdab1fa1f8f7c62f9bb1a60821
if [ ! -d open-instruct-repo ]; then
    git clone https://github.com/allenai/open-instruct.git open-instruct-repo
    git -C open-instruct-repo checkout --quiet "$OPEN_INSTRUCT_COMMIT"
    git -C open-instruct-repo apply ../setup/open_instruct.patch
fi

echo "=== Check ==="
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
python -c "
import flash_attn, json_repair, ray, scipy, sklearn, torch, transformers, vllm
from torch.distributed.tensor import DTensor
from src.utils import format_prompt
print('Setup complete: torch', torch.__version__, '| transformers', transformers.__version__)
"
