"""Run the frozen residual variants and reference controllers on identical starts."""
import argparse
from pathlib import Path

from .adaptive_setup import load_models, read
from .adaptive_trials import run
from .efficient_setup import controls, settings


def build(cfg, decision, device):
    return controls(cfg, *load_models(cfg, device), decision["limits_mm"], decision["threshold"])


def check_run(root):
    cfg = read(root / "manifest.json")
    if cfg["profile"] != "full" or cfg["runtime"]["device"] != "cpu":
        raise ValueError("Testing requires full CPU validation")
    if cfg != settings("full") | {"runtime": cfg["runtime"]}:
        raise ValueError("Experiment inputs differ from validation")
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    check_run(args.run)
    run(args.run, args.workers, build)
