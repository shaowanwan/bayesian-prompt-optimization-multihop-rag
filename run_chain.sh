#!/bin/bash
# Full chain: baseline dev100 -> MIPROv2 light -> optimized dev100.
# Task model = Llama-3.1-8B (vLLM endpoint); teacher/proposer = qwen-plus.
# Requires: DASHSCOPE_API_KEY, and VLLM_API_KEY (or a .vllm_key file) for the vLLM endpoint.
cd "$(dirname "$0")"
: "${DASHSCOPE_API_KEY:?set DASHSCOPE_API_KEY}"
export LLM_MODEL_NAME=llama-3.1-8b PROMPT_MODEL_NAME=qwen-plus
mkdir -p outputs
set -e
date; .venv/bin/python run_eval.py dev 100 > outputs/chain_1_base.log 2>&1; grep "^R@5" outputs/chain_1_base.log
date; .venv/bin/python optimize.py light > outputs/chain_2_opt.log 2>&1; grep "^saved" outputs/chain_2_opt.log
CK=$(ls -t outputs/optimized_react_light_llama-3.1-8b_*.json | head -1)
date; .venv/bin/python run_eval.py dev 100 "$CK" > outputs/chain_3_opt_eval.log 2>&1; grep "^R@5" outputs/chain_3_opt_eval.log
date; echo CHAIN_DONE
