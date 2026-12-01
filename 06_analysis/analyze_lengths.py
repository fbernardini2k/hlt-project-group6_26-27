"""Token length statistics of the UltraFeedback dataset, to choose max_length and max_prompt_length.

Usage:
    python analyze_lengths.py --config config_kaggle.yaml
"""

import argparse
import random

import yaml
from datasets import load_dataset
from transformers import AutoTokenizer

PERCENTILES = [50, 90, 95, 99, 99.5, 100]
THRESHOLDS = [512, 768, 1024, 1280, 1536, 2048]


def percentile(sorted_values, p):
    idx = min(len(sorted_values) - 1, round(p / 100 * (len(sorted_values) - 1)))
    return sorted_values[idx]


def lengths(ds, tokenizer):
    def count(ex):
        prompt = tokenizer.apply_chat_template(ex["prompt"], tokenize=False, add_generation_prompt=True)

        chosen = tokenizer.apply_chat_template(ex["prompt"] + ex["chosen"], tokenize=False)
        rejected = tokenizer.apply_chat_template(ex["prompt"] + ex["rejected"], tokenize=False)
        
        tok = lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])
        
        return {"prompt_len": tok(prompt), "chosen_len": tok(chosen), "rejected_len": tok(rejected)}

    return ds.map(count, remove_columns=ds.column_names)


def padded_cost(full_lens, batch_size, max_length, seed):
    """Tokens processed with dynamic padding (each batch padded to its longest sequence), random batches."""
    lens = [min(n, max_length) for n in full_lens]
    random.Random(seed).shuffle(lens)
    return sum(max(lens[i:i + batch_size]) * len(lens[i:i + batch_size]) for i in range(0, len(lens), batch_size))


def report(name, stats, batch_size, seed):
    p, c, r = stats["prompt_len"], stats["chosen_len"], stats["rejected_len"]
    full = [max(a, b) for a, b in zip(c, r)]  # chosen and rejected share the padding in TRL
    n = len(p)
    print(f"\n=== {name}: {n} pairs")
    print("percentile  " + "  ".join(f"p{q:<6}" for q in PERCENTILES))
    for label, values in [("prompt", p), ("prompt+chosen", c), ("prompt+rejected", r)]:
        s = sorted(values)
        print(f"{label:<16}" + "  ".join(f"{percentile(s, q):<7}" for q in PERCENTILES))

    base = padded_cost(full, batch_size, max(full), seed)
    print("\nthreshold  dropped(prompt>thr)  truncated(full>thr, kept)  rel. cost (padding, vs no limit)")
    for t in THRESHOLDS:
        dropped = sum(x > t for x in p)
        truncated = sum(f > t and x <= t for f, x in zip(full, p))
        cost = padded_cost(full, batch_size, t, seed) / base
        print(f"{t:<10} {dropped:>5} ({dropped / n:6.1%})      {truncated:>5} ({truncated / n:6.1%})              {cost:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    cli = parser.parse_args()

    with open(cli.config) as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    batch_size = cfg["dpo"]["per_device_train_batch_size"]

    splits = [data_cfg["split"]] + ([data_cfg["val_split"]] if data_cfg.get("val_split") else [])
    for split in splits:
        ds = load_dataset(data_cfg["source"], split=split)
        report(split, lengths(ds, tokenizer), batch_size, cfg["seed"])


if __name__ == "__main__":
    main()
