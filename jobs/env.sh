# Sourced by the job scripts: loads the modules and the conda environment. Adapt it to your cluster.
CONDA_ENV="${1:-safety_analyst}"

module purge
module load 2023
module load Anaconda3/2023.07-2
module load CUDA/12.1.1
export CUDA_HOME=$(dirname "$(dirname "$(which nvcc)")")

export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD"
source activate "$CONDA_ENV"

WORK_DIR=$(python -c "from src.paths import WORK_DIR; print(WORK_DIR)")
