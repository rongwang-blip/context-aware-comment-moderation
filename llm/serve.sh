#!/bin/bash
# Serve the LLM with vLLM on Great Lakes, for the live tier (llm/src/llm/tier.py) and the offline runs (llm.run).
#
#   sbatch llm/serve.sh                     # then find the node: squeue -u $USER
#   ssh -N -L 8001:<node>:8001 <uniqname>@greatlakes.arc-ts.umich.edu    # from your laptop, to reach it locally
#
# vLLM pins its own torch, so it lives in its own environment, not the project's:
#   python3 -m venv ~/vllm-env && ~/vllm-env/bin/pip install vllm
#
# TODO (Member A): account, and a partition whose GPUs fit the model (check the GPU type and memory first).
#SBATCH --job-name=vllm-moderation
#SBATCH --account=TODO
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail

MODEL=${MODEL:-openai/gpt-oss-safeguard-20b}
PORT=${PORT:-8001}
echo "Serving $MODEL on $(hostname):$PORT"
exec ~/vllm-env/bin/vllm serve "$MODEL" --port "$PORT" --host 0.0.0.0 --max-model-len 8192
