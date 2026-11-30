"""Build the corpus and train/dev/test splits from a HoVer file (read-only source).

Source: a JSON list of HoVer claims in MuSiQue-style format, where the first 1000
claims carry 10 TF-IDF distractors each (corpus = all paragraphs in the file).
Follows the DSPy agents tutorial: 3-hop claims only, one claim per hpqa_id,
seeded shuffle, 100 train / 100 dev / rest test.
"""
import json
import random
import sys

src = sys.argv[1]
data = json.load(open(src))

corpus = {}
for x in data:
    for p in x["paragraphs"]:
        corpus[p["title"]] = p["paragraph_text"]

seen, claims = set(), []
for x in data[:1000]:  # only these have distractors
    if x["_hover_hop"] != 3 or x["_hpqa_id"] in seen:
        continue
    seen.add(x["_hpqa_id"])
    titles = sorted({p["title"] for p in x["paragraphs"] if p["is_supporting"]})
    claims.append({"id": x["id"], "claim": x["question"], "titles": titles})

random.Random(0).shuffle(claims)
splits = {"train": claims[:100], "dev": claims[100:200], "test": claims[200:]}

json.dump(corpus, open("data/corpus.json", "w"), ensure_ascii=False)
json.dump(splits, open("data/splits.json", "w"), ensure_ascii=False, indent=1)
print("corpus", len(corpus), {k: len(v) for k, v in splits.items()})
