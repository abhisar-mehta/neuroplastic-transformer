import argparse
import numpy as np
from transformers import AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="data/train.bin")
    parser.add_argument("--num-tokens", type=int, default=100_000_000)
    args = parser.parse_args()

    import os
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )

    all_tokens = []
    total = 0
    pbar = tqdm(total=args.num_tokens, desc="Tokenizing", unit="tok")

    for example in ds:
        tokens = tokenizer.encode(example["text"])
        all_tokens.extend(tokens)
        total += len(tokens)
        pbar.update(len(tokens))
        if total >= args.num_tokens:
            break

    pbar.close()

    arr = np.array(all_tokens[:args.num_tokens], dtype=np.uint16)
    arr.tofile(args.output)
    print(f"Saved {len(arr):,} tokens to {args.output} ({arr.nbytes / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
