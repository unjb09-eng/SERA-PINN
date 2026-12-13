"""Run a single method, benchmark and seed from the paper."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GROUP = {
    "uniform": "uniform",
    "fixed": "uniform",
    "lhs": "baselines",
    "rar_g": "baselines",
    "rad": "baselines",
    "r3": "baselines",
    "sera": "sera",
}
PROBLEMS = ("beam2d", "le1", "truss72_lc1", "truss72_lc2")


def configuration(method, problem):
    def load(name):
        return json.loads(
            (ROOT / "configs" / f"{name}.json").read_text(encoding="utf-8")
        )

    cfg = {**load("common"), **load(method)}
    if method == "sera":
        cfg.update(
            cfg.pop("benchmarks")["truss72" if problem.startswith("truss") else problem]
        )
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=GROUP, required=True)
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Load the problem and reference data on CPU without training.",
    )
    args = parser.parse_args()
    cfg = configuration(args.method, args.problem)
    if args.seed not in cfg["seeds"]:
        parser.error("The paper uses seeds 1234 to 1243.")
    if args.output is None:
        args.output = ROOT / "outputs" / args.method / args.problem / f"seed{args.seed}"

    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    if args.check:
        args.device = "cpu"
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    group = GROUP[args.method]
    domain = "bending" if args.problem == "beam2d" else "elastic"
    solvers = ROOT / "solvers"
    samplers = ROOT / "samplers" / group
    paths = [
        solvers / group / domain,
        solvers / group,
        solvers / domain,
        solvers,
        samplers,
    ]
    if group == "sera":
        paths.append(
            samplers / ("truss72" if args.problem.startswith("truss") else args.problem)
        )
    sys.path[:0] = [str(p) for p in paths]

    import engine

    if args.check:
        engine.precision("cpu")
        problem = engine.Problem(args.problem, cfg, "cpu", args.seed)
        engine.Evaluator(problem)
        print(
            f"{args.method} {args.problem} seed {args.seed}: configuration and references loaded"
        )
        return
    engine.train(args, cfg)


if __name__ == "__main__":
    main()
