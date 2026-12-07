"""Train MoDE-VLA on an existing user LeRobot dataset using one JSON config."""

import argparse
import dataclasses
from pathlib import Path

from openpi.training.mode_config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--compute-norm-stats", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.compute_norm_stats:
        if args.resume:
            parser.error("--resume applies to training, not normalization statistics")
        from scripts.compute_norm_stats import compute  # noqa: PLC0415

        compute(cfg)
        return
    if args.resume:
        cfg = dataclasses.replace(cfg, resume=True, overwrite=False)
    from scripts.train import init_logging  # noqa: PLC0415
    from scripts.train import main as train  # noqa: PLC0415

    init_logging()
    train(cfg)


if __name__ == "__main__":
    main()
