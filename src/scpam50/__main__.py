"""Command-line entry point.

    python -m scpam50 prepare --h5ad path/to/atlas.h5ad
    python -m scpam50 audit | benchmark | stability | cohort | heterogeneity | interpret
    python -m scpam50 all
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

STAGES = ["prepare", "design", "audit", "benchmark", "stability", "cohort", "heterogeneity", "interpret"]


def _run(stage: str, args) -> None:
    t0 = time.time()
    print(f"\n=== {stage} ===", flush=True)
    if stage == "prepare":
        from . import config as C
        from .data import build
        print(json.dumps(build(Path(args.h5ad) if args.h5ad else C.H5AD_PATH), indent=2))
    else:
        import importlib
        kwargs = {"quick": args.quick}
        if stage == "benchmark":
            kwargs["resume"] = args.resume
        importlib.import_module(f".experiments.{stage}", __package__).run(**kwargs)
    print(f"=== {stage} done in {time.time() - t0:.0f}s ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(prog="scpam50")
    p.add_argument("stage", choices=STAGES + ["all"])
    p.add_argument("--h5ad", help="path to the atlas .h5ad (prepare stage)")
    p.add_argument("--quick", action="store_true", help="fewer permutations / bootstraps, for smoke tests")
    p.add_argument("--resume", action="store_true", help="benchmark: reuse stored out-of-fold predictions")
    args = p.parse_args()
    for stage in (STAGES if args.stage == "all" else [args.stage]):
        _run(stage, args)


if __name__ == "__main__":
    main()
