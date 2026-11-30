#!/bin/bash
# Serve the task model with vLLM (OpenAI-compatible API on port 8765).
# Submit with:
#   sbatch --export=ALL,VLLM_KEY,MODEL_DIR=/path/to/Llama-3.1-8B-Instruct,PYTHON=/path/to/env/bin/python serve_vllm.sbatch
#SBATCH --job-name=dspy_vllm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=vllm_%j.log
#SBATCH --error=vllm_%j.log
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
: "${VLLM_KEY:?set VLLM_KEY}" "${MODEL_DIR:?set MODEL_DIR}"
PYTHON=${PYTHON:-python}

hostname; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

# Use the first assigned GPU that is empty and passes a real CUDA allocation test.
# (Guards against a faulty or already-occupied GPU; exits instead of sharing one.)
PICK=""
for g in ${CUDA_VISIBLE_DEVICES//,/ }; do
  used=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ "$used" -lt 500 ] && CUDA_VISIBLE_DEVICES=$g $PYTHON -c "import torch;torch.zeros(1,device='cuda')" >/dev/null 2>&1; then PICK=$g; break; fi
  echo "GPU $g unusable (used=${used}MiB or CUDA test failed)"
done
[ -z "$PICK" ] && { echo "NO_USABLE_GPU"; exit 3; }
echo "USING_GPU $PICK"

CUDA_VISIBLE_DEVICES=$PICK $PYTHON -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_DIR" \
  --served-model-name llama-3.1-8b \
  --host 0.0.0.0 --port 8765 --api-key "$VLLM_KEY" \
  --max-model-len 32768 --gpu-memory-utilization 0.90 --dtype float16
echo "vllm exited with code $?"
