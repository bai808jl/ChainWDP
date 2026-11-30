"""Command-line entry points."""

import argparse
import json
import math
from pathlib import Path

from .data import INFO


def read_config(path):
    c = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in [
        "rounds",
        "local_steps",
        "batch_size",
        "institutions",
        "monitor_every",
        "checkpoint_every",
    ]:
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ["partition_alpha", "learning_rate", "clip", "epsilon"]:
        if not math.isfinite(c[key]) or c[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    for key in ["kappa", "wasserstein", "audit_budget"]:
        if not math.isfinite(c[key]) or c[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if c["dataset"] not in INFO or not 0 < c["delta"] < 1:
        raise ValueError("Invalid dataset or delta")
    if not 0 < c["min_noise_ratio"] < 1 or not 0 <= c["coverage_floor"] <= 1:
        raise ValueError("Invalid audit constraints")
    if not 0 <= c["learning_rate_floor"] <= 1:
        raise ValueError("Invalid learning-rate floor")
    return c


def main(argv=None):
    parser = argparse.ArgumentParser(prog="chainwdp")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download", help="Download verified MedMNIST archives")
    fetch.add_argument("--dataset", choices=list(INFO), required=True)
    fetch.add_argument("--data-dir", default="data")
    smoke = commands.add_parser("smoke", help="Check synthetic training and replay")
    smoke.add_argument("--device", default="cpu")
    train = commands.add_parser("train", help="Run one federated training job")
    train.add_argument("--config", required=True)
    train.add_argument("--data-dir", default="data")
    train.add_argument("--out", required=True)
    train.add_argument(
        "--method", choices=["chainwdp", "uniform", "pol_lite", "full_replay"], default="chainwdp"
    )
    train.add_argument("--attack", choices=["none", "fixed", "rotating"], default="none")
    train.add_argument("--device", default="cpu")
    train.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "download":
        from .data import download

        print(download(args.dataset, args.data_dir))
    elif args.command == "smoke":
        from .smoke import check

        print(json.dumps(check(args.device)))
    else:
        from .runner import run

        result = run(
            read_config(args.config),
            args.data_dir,
            args.out,
            method=args.method,
            attack=args.attack,
            device=args.device,
            resume=args.resume,
        )
        print(json.dumps(result["test_metrics"]))


if __name__ == "__main__":
    main()
