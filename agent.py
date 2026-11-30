"""ReAct agent for HoVer multi-hop title retrieval, after the DSPy agents tutorial.

Only change from the tutorial: the remote ColBERTv2 search is replaced by a
local BM25 index over data/corpus.json.
"""
import json
import os
import re

import dspy
from rank_bm25 import BM25Okapi

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------- retrieval ----------
_corpus = json.load(open(os.path.join(HERE, "data/corpus.json")))
_titles = list(_corpus)
_tok = lambda s: re.findall(r"\w+", s.lower())
_bm25 = BM25Okapi([_tok(t + " " + _corpus[t]) for t in _titles])
_lower = {t.lower(): t for t in _titles}


def search(query: str, k: int) -> list[str]:
    scores = _bm25.get_scores(_tok(query))
    top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [f"{_titles[i]} | {_corpus[_titles[i]]}" for i in top]


def search_wikipedia(query: str) -> list[str]:
    """Returns top-5 results and then the titles of the top-5 to top-30 results."""
    topK = search(query, 30)
    titles, topK = [f"`{x.split(' | ')[0]}`" for x in topK[5:30]], topK[:5]
    return topK + [f"Other retrieved pages have titles: {', '.join(titles)}."]


def lookup_wikipedia(title: str) -> str:
    """Returns the text of the Wikipedia page, if it exists."""
    t = _lower.get(title.strip().strip("`").lower())
    if t is None:
        return f"No Wikipedia page found for title: {title}"
    return f"{t} | {_corpus[t]}"


# ---------- data ----------
def load_split(name):
    rows = json.load(open(os.path.join(HERE, "data/splits.json")))[name]
    return [dspy.Example(claim=r["claim"], titles=r["titles"]).with_inputs("claim") for r in rows]


# ---------- metric ----------
def top5_recall(example, pred, trace=None):
    gold = example.titles
    got = [str(t).strip().strip("`") for t in (pred.titles or [])][:5]
    recall = sum(x in got for x in gold) / len(gold)
    if trace is not None:  # bootstrapping: keep only perfect trajectories
        return recall >= 1.0
    return recall


# ---------- LM + program ----------
def make_lm(model=None, **kw):
    model = model or os.environ.get("LLM_MODEL_NAME", "qwen-plus")
    if model.startswith("llama"):  # local vLLM service reached through the SSH tunnel
        return dspy.LM(
            f"openai/{model}",
            api_base=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8765/v1"),
            api_key=os.environ.get("VLLM_API_KEY") or open(os.path.join(HERE, ".vllm_key")).read().strip(),
            temperature=kw.pop("temperature", 0.0),
            max_tokens=kw.pop("max_tokens", 2048),
            **kw,
        )
    return dspy.LM(
        f"openai/{model}",
        api_base=os.environ.get("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        api_key=os.environ["DASHSCOPE_API_KEY"],
        temperature=kw.pop("temperature", 0.0),
        max_tokens=kw.pop("max_tokens", 2048),
        extra_body={"enable_thinking": False},
        **kw,
    )


def make_react(max_iters=20):
    instructions = "Find all Wikipedia titles relevant to verifying (or refuting) the claim."
    signature = dspy.Signature("claim -> titles: list[str]", instructions)
    return dspy.ReAct(signature, tools=[search_wikipedia, lookup_wikipedia], max_iters=max_iters)


def usage_summary(lm):
    calls = len(lm.history)
    pt = sum((h.get("usage") or {}).get("prompt_tokens", 0) for h in lm.history)
    ct = sum((h.get("usage") or {}).get("completion_tokens", 0) for h in lm.history)
    return {"calls": calls, "prompt_tokens": pt, "completion_tokens": ct}
