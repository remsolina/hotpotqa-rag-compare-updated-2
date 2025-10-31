import os
import json
import pandas as pd
def main():
    os.makedirs("data/corpus", exist_ok=True)
    corpus = []
    seen = set()
    with open("data/eval/eval_1000.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            for idx, c in enumerate(ex["candidates"]):
                key = (c["title"], c["text"])
                if key in seen:
                    continue
                seen.add(key)
                para_id = f"{c['title']}:::{hash(c['text'])}"
                corpus.append({"para_id": para_id, "title": c["title"], "text": c["text"]})
    pd.DataFrame(corpus).to_parquet("data/corpus/corpus.parquet", index=False)
if __name__ == "__main__":
    main()
