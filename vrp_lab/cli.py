"""Command line interface for vrp-lab.

Subcommands: ``demo``, ``solve``, ``generate`` and ``compare``.
Every subcommand supports ``--json`` for machine-readable output.
"""

from __future__ import annotations

import argparse
import json
import sys

from .core import (
    EXACT_MAX_CUSTOMERS,
    Instance,
    Solution,
    compare,
    generate_instance,
    instance_to_dict,
    load_instance,
    save_instance,
    solve,
)


def _format_solution(sol: Solution) -> str:
    lines = [
        f"method: {sol.method}",
        f"total cost: {sol.cost:.2f}",
        f"routes: {sol.num_routes} "
        f"(min-vehicles lower bound: {sol.instance.min_vehicles_lower_bound})",
        f"feasible: {'yes' if sol.is_feasible() else 'NO'}",
    ]
    for i, (route, load) in enumerate(zip(sol.routes, sol.loads), start=1):
        stops = " -> ".join(str(cid) for cid in route)
        lines.append(f"  route {i}: depot -> {stops} -> depot  (load {load:g})")
    for problem in sol.problems():
        lines.append(f"  problem: {problem}")
    return "\n".join(lines)


def _format_table(solutions: list[Solution]) -> str:
    header = f"{'method':<18} {'cost':>10} {'routes':>7} {'feasible':>9}"
    lines = [header, "-" * len(header)]
    for sol in solutions:
        lines.append(
            f"{sol.method:<18} {sol.cost:>10.2f} {sol.num_routes:>7} "
            f"{'yes' if sol.is_feasible() else 'NO':>9}"
        )
    return "\n".join(lines)


def _instance_summary(instance: Instance) -> str:
    return (
        f"instance: {len(instance.customers)} customers, "
        f"capacity {instance.capacity:g}, depot {instance.depot}, "
        f"total demand {instance.total_demand:g}, "
        f"min-vehicles lower bound {instance.min_vehicles_lower_bound}"
    )


def _emit(payload: dict, text: str, as_json: bool) -> None:
    print(json.dumps(payload, indent=2) if as_json else text)


def cmd_demo(args: argparse.Namespace) -> int:
    instance = generate_instance(
        num_customers=args.customers, capacity=args.capacity, seed=args.seed
    )
    solutions = compare(instance, improve_flag=True)
    # Also show the raw (unimproved) heuristics so the gain is visible.
    raw = [solve(instance, m) for m in ("nearest", "savings", "sweep")]
    text_lines = [_instance_summary(instance), "", "raw heuristics:"]
    text_lines.append(_format_table(raw))
    text_lines += ["", "with 2-opt + relocate improvement:"]
    text_lines.append(_format_table(solutions))
    best = min(solutions, key=lambda s: s.cost)
    text_lines += ["", "best solution:", _format_solution(best)]
    if len(instance.customers) > EXACT_MAX_CUSTOMERS:
        text_lines.append(
            f"(exact solver skipped: {len(instance.customers)} customers "
            f"> {EXACT_MAX_CUSTOMERS})"
        )
    payload = {
        "instance": instance_to_dict(instance),
        "raw": [s.to_dict() for s in raw],
        "improved": [s.to_dict() for s in solutions],
        "best": best.to_dict(),
    }
    _emit(payload, "\n".join(text_lines), args.json)
    return 0


def cmd_solve(args: argparse.Namespace) -> int:
    instance = load_instance(args.instance)
    sol = solve(instance, method=args.method, improve_flag=args.improve)
    payload = {"instance": instance_to_dict(instance), "solution": sol.to_dict()}
    _emit(payload, _instance_summary(instance) + "\n" + _format_solution(sol), args.json)
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    instance = generate_instance(
        num_customers=args.customers,
        capacity=args.capacity,
        seed=args.seed,
        size=args.size,
    )
    if args.output:
        save_instance(instance, args.output)
        if not args.json:
            print(_instance_summary(instance))
            print(f"written to {args.output}")
            return 0
    print(json.dumps(instance_to_dict(instance), indent=2))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    if args.instance:
        instance = load_instance(args.instance)
    else:
        instance = generate_instance(
            num_customers=args.customers, capacity=args.capacity, seed=args.seed
        )
    solutions = compare(instance, improve_flag=not args.no_improve)
    text = _instance_summary(instance) + "\n\n" + _format_table(solutions)
    best = min(solutions, key=lambda s: s.cost)
    text += "\n\nbest solution:\n" + _format_solution(best)
    payload = {
        "instance": instance_to_dict(instance),
        "results": [s.to_dict() for s in solutions],
        "best": best.to_dict(),
    }
    _emit(payload, text, args.json)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vrp-lab",
        description="Capacitated Vehicle Routing Problem (CVRP) heuristic toolkit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_instance_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--customers", type=int, default=12,
                       help="number of customers to generate (default 12)")
        p.add_argument("--capacity", type=float, default=30,
                       help="vehicle capacity (default 30)")
        p.add_argument("--seed", type=int, default=42,
                       help="random seed (default 42)")

    p_demo = sub.add_parser("demo", help="seeded instance, compare all solvers")
    add_instance_args(p_demo)
    p_demo.add_argument("--json", action="store_true", help="JSON output")
    p_demo.set_defaults(func=cmd_demo)

    p_solve = sub.add_parser("solve", help="solve an instance JSON file")
    p_solve.add_argument("instance", help="path to instance JSON")
    p_solve.add_argument(
        "--method", choices=("nearest", "savings", "sweep", "exact"),
        default="savings", help="solver to use (default savings)",
    )
    p_solve.add_argument("--improve", action="store_true",
                         help="apply 2-opt + relocate local search")
    p_solve.add_argument("--json", action="store_true", help="JSON output")
    p_solve.set_defaults(func=cmd_solve)

    p_gen = sub.add_parser("generate", help="generate a random instance as JSON")
    add_instance_args(p_gen)
    p_gen.add_argument("--size", type=float, default=100.0,
                       help="side length of the square area (default 100)")
    p_gen.add_argument("--output", "-o", help="write JSON to this file")
    p_gen.add_argument("--json", action="store_true",
                       help="JSON output (the default for this command)")
    p_gen.set_defaults(func=cmd_generate)

    p_cmp = sub.add_parser(
        "compare", help="compare all methods on a file or generated instance"
    )
    p_cmp.add_argument("instance", nargs="?", help="path to instance JSON (optional)")
    add_instance_args(p_cmp)
    p_cmp.add_argument("--no-improve", action="store_true",
                       help="skip 2-opt + relocate improvement")
    p_cmp.add_argument("--json", action="store_true", help="JSON output")
    p_cmp.set_defaults(func=cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
