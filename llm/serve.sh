#!/bin/bash
# Great Lakes Slurm job for LLM inference. Owner: Member A.
# TODO: set account, partition (gpu / spgpu), GPU type, time, and the vLLM launch.
#SBATCH --job-name=llm-moderation
#SBATCH --gpus=1
#SBATCH --time=04:00:00
set -euo pipefail
python -m llm.run "$@"
