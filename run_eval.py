"""Evaluate a ReAct agent (unoptimized, or a saved optimized one) on a split.

Usage: run_eval.py <split> <n> [optimized.json]
Saves per-claim predictions + full trajectories to outputs/.
"""
import json
import os
import sys
import time

import dspy

from agent import load_split, make_lm, make_react, top5_recall, usage_summary

split, n = sys.argv[1], int(sys.argv[2])
ckpt = sys.argv[3] if len(sys.argv) > 3 else None

lm = make_lm()
dspy.configure(lm=lm)
react = make_react()
if ckpt:
    react.load(ckpt)

examples = load_split(split)[:n]
evaluate = dspy.Evaluate(devset=examples, metric=top5_recall, num_threads=16,
                         display_progress=True, display_table=0, provide_traceback=True)
res = evaluate(react)

rows = []
for ex, pred, score in res.results:
    rows.append({
        "claim": ex.claim, "gold": ex.titles,
        "pred": list(getattr(pred, "titles", None) or []),
        "recall5": float(score),
        "trajectory": {k: str(v) for k, v in (getattr(pred, "trajectory", None) or {}).items()},
        "reasoning": getattr(pred, "reasoning", None),
    })

tag = f"{split}{n}_{'opt' if ckpt else 'base'}_{lm.model.split('/')[-1]}_{time.strftime('%Y%m%d_%H%M%S')}"
os.makedirs("outputs", exist_ok=True)
out = {"tag": tag, "model": lm.model, "checkpoint": ckpt, "n": len(rows),
       "recall5": res.score, "usage": usage_summary(lm), "rows": rows}
json.dump(out, open(f"outputs/eval_{tag}.json", "w"), ensure_ascii=False, indent=1)
print(f"R@5 = {res.score}  n={len(rows)}  usage={out['usage']}  -> outputs/eval_{tag}.json")
