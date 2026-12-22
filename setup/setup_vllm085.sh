#!/bin/bash
# Second environment, only needed for the xgrammar runs of the decoding benchmark.
# vLLM 0.8.5 is the first release we found in which xgrammar accepts the enum fields of our JSON schema.
set -e

if command -v module >/dev/null; then
    module purge
    module load 2023
    module load Anaconda3/2023.07-2
fi
export PYTHONNOUSERSITE=1

conda create -n safety_analyst_vllm085 python=3.11 -y
source activate safety_analyst_vllm085
pip install vllm==0.8.5 transformers==4.51.3 json_repair==0.30.0 codecarbon psutil py-spy ray pydantic
