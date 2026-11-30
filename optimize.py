"""Optimize the ReAct agent with MIPROv2 (settings follow the DSPy agents tutorial).

Usage: optimize.py [auto=light|medium|heavy]
Task model = LLM_MODEL_NAME; proposer/teacher = PROMPT_MODEL_NAME (default: same).
"""
import json
import os
import sys
import time

import dspy

from agent import load_split, make_lm, make_react, top5_recall, usage_summary

auto = sys.argv[1] if len(sys.argv) > 1 else "light"

lm = make_lm()
prompt_lm = make_lm(os.environ.get("PROMPT_MODEL_NAME") or None, temperature=0.7)
dspy.configure(lm=lm)

react = make_react()
trainset = load_split("train")

tp = dspy.MIPROv2(metric=top5_recall, auto=auto, num_threads=16,
                  teacher_settings=dict(lm=prompt_lm), prompt_model=prompt_lm, max_errors=999)
optimized = tp.compile(react, trainset=trainset, max_bootstrapped_demos=3, max_labeled_demos=0)

tag = f"{auto}_{lm.model.split('/')[-1]}_{time.strftime('%Y%m%d_%H%M%S')}"
os.makedirs("outputs", exist_ok=True)
optimized.save(f"outputs/optimized_react_{tag}.json")
usage = {"task_lm": usage_summary(lm), "prompt_lm": usage_summary(prompt_lm)}
json.dump(usage, open(f"outputs/optimize_usage_{tag}.json", "w"), indent=1)
print("saved", f"outputs/optimized_react_{tag}.json", usage)
for name, p in optimized.named_predictors():
    print(f"\n=== {name} ===\n{p.signature.instructions}\n(demos: {len(p.demos)})")
