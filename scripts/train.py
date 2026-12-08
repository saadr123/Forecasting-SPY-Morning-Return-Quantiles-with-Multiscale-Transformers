#!/usr/bin/env python3
"""Train both Transformers across seeds and save their weights.

Each model is trained three times. The seeds are not there to pick a
winner: averaging the three predictions is what we report, and the spread
across them tells us how much of any gap between the two architectures is
just the random draw.

    python scripts/train.py --dataset-dir path/to/spy_quantiles_... \
                            --out Demo/DemoPreloadedFiles
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import Dataset                       # noqa: E402
from src.models import MODEL_CLASSES, count_parameters  # noqa: E402
from src.training import Trainer, get_device       # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", required=True,
                   help="Folder holding manifest.json and the .npz splits.")
    p.add_argument("--out", default="Demo/DemoPreloadedFiles",
                   help="Where the .pt checkpoints are written.")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--device", default="auto",
                   help="auto, cpu, or cuda.")
    p.add_argument("--max-epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--quiet", action="store_true",
                   help="Hide the per-epoch validation loss.")
    return p.parse_args()


def main():
    args = parse_args()

    data = Dataset(args.dataset_dir)
    device = get_device(args.device)
    print(f"dataset {data.version}")
    print(f"device  {device}")

    train = data.load("train")
    validation = data.load("validation")
    print(f"train   {train.X.shape}")
    print(f"val     {validation.X.shape}")

    for name, cls in MODEL_CLASSES.items():
        print(f"{name:26s} {count_parameters(cls()):,} parameters")

    trainer = Trainer(
        X_train=train.X,
        y_train=train.y,
        X_val=validation.X,
        y_val=validation.y,
        quantiles=data.quantiles,
        device=device,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch

    for seed in args.seeds:
        for name, model_class in MODEL_CLASSES.items():
            print(f"\ntraining {name}, seed {seed}")
            started = time.time()
            model = trainer.train(
                model_class,
                seed=seed,
                max_epochs=args.max_epochs,
                patience=args.patience,
                verbose=not args.quiet,
            )
            path = out_dir / f"{model_class.__name__}_seed{seed}.pt"
            torch.save(model.state_dict(), path)
            print(f"  saved {path}  ({time.time() - started:.0f}s)")

    print(f"\nwrote {len(args.seeds) * len(MODEL_CLASSES)} checkpoints "
          f"to {out_dir}")


if __name__ == "__main__":
    main()
