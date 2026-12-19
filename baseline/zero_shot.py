#!/usr/bin/env python3
"""Zero-shot baseline: an all-zero vector at every scored site (the frozen model as is).

Writes <output_dir>/tv_{task}_L{layer}_P{pos}.npy for every scored site.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from method.train_ltv import DEFAULT_SITES, parse_sites  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="sst2,trec")
    ap.add_argument("--sites", default=DEFAULT_SITES)
    ap.add_argument("--hidden_size", type=int, default=1536)
    ap.add_argument("--output_dir", default="/home/user/checkpoints/zero_shot")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        for layer, pos in parse_sites(args.sites):
            np.save(os.path.join(args.output_dir, f"tv_{task}_L{layer}_P{pos}.npy"),
                    np.zeros(args.hidden_size, dtype=np.float32))
    print(f"wrote zero vectors to {args.output_dir}")


if __name__ == "__main__":
    main()
