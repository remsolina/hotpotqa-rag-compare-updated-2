import os
from datasets import load_dataset
import pandas as pd
def main():
    os.makedirs("data/raw", exist_ok=True)
    ds = load_dataset("hotpot_qa", "distractor")
    for split in ["train", "validation"]:
        df = pd.DataFrame(ds[split])
        df.to_parquet(f"data/raw/hotpotqa_{split}.parquet", index=False)
if __name__ == "__main__":
    main()
