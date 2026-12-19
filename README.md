# vrp-lab

[![Python](https://img.shields.io/badge/python-%3E%3D3.9-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen.svg)](#installation)

A small, dependency-free toolkit for the **Capacitated Vehicle Routing
Problem (CVRP)**: one depot, customers with demands, and a homogeneous fleet
of capacity-limited vehicles. Every route starts and ends at the depot, each
customer is visited exactly once, no route may exceed the vehicle capacity,
and the goal is to minimise total travelled (Euclidean) distance.

It implements the classic construction heuristics side by side — nearest
neighbor, Clarke–Wright savings, and the sweep algorithm — plus intra-route
2-opt and inter-route relocate local search, and an exact set-partitioning
solver for tiny instances so heuristic quality can be measured against a
provable optimum instead of guessed. Pure Python standard library, zero
third-party dependencies.

## Features

- **Instance model with validation** — depot, customers (`id`, `x`, `y`,
  `demand`), vehicle capacity, optional `max_vehicles`; duplicate ids,
  negative demands, non-positive capacity, and demands above capacity are
  rejected up front.
- **Three construction heuristics**
  - *Nearest neighbor* — greedily drive to the nearest customer that still
    fits; start a new route when the vehicle is full.
  - *Clarke–Wright savings* — merge route ends in decreasing order of
    `s(i, j) = d(depot, i) + d(depot, j) - d(i, j)`, respecting capacity.
  - *Sweep* — sort customers by polar angle around the depot and pack them
    into routes in angular order.
- **Local search** — best-improvement intra-route **2-opt** and inter-route
  **relocate** (move one customer to its best position in another route),
  alternated until neither helps. Improvement never worsens a solution and
  always preserves feasibility.
- **Exact solver for small instances** (≤ 8 customers) — cheapest tour for
  every capacity-feasible subset, then a set-partitioning DP; respects
  `max_vehicles` and reports infeasibility. Larger instances raise a clear
  error rather than hanging.
- **Feasibility checking** — `Solution.problems()` lists every violation
  (missing/duplicated customers, overloaded routes, too many vehicles).
- **Min-vehicles lower bound** — `ceil(total demand / capacity)`, a valid
  bound on the *number of routes* (not a distance bound).
- **Seeded random generation** — uniform customers in a square, depot at the
  centre, integer demands; fully deterministic for a given seed.
- **JSON instance format** for load/save (documented below), and a CLI with
  `demo`, `solve`, `generate`, and `compare` subcommands, all supporting
  `--json` output.

## Installation

Requires Python ≥ 3.9. No third-party dependencies.

```bash
git clone https://github.com/zhengas2o3/vrp-lab.git
cd vrp-lab
pip install .
```

Or run it straight from the checkout without installing:

```bash
python3 -m vrp_lab demo
```

## Quickstart

Compare all solvers on a seeded 12-customer instance:

```bash
$ vrp-lab demo
instance: 12 customers, capacity 30, depot (50.0, 50.0), total demand 48, min-vehicles lower bound 2

raw heuristics:
method                   cost  routes  feasible
-----------------------------------------------
nearest                383.51       2       yes
savings                336.99       2       yes
sweep                  396.41       2       yes

with 2-opt + relocate improvement:
method                   cost  routes  feasible
-----------------------------------------------
nearest+improve        337.84       2       yes
savings+improve        336.99       2       yes
sweep+improve          337.84       2       yes

best solution:
method: savings+improve
total cost: 336.99
routes: 2 (min-vehicles lower bound: 2)
feasible: yes
  route 1: depot -> 7 -> 10 -> 5 -> 11 -> 2 -> 4 -> 1 -> 8 -> 9 -> depot  (load 29)
  route 2: depot -> 6 -> 12 -> 3 -> depot  (load 19)
(exact solver skipped: 12 customers > 8)
```

Generate an instance file, then solve it (here 8 customers, so the exact
solver can certify that the improved heuristic is already optimal):

```bash
$ vrp-lab generate --customers 8 --capacity 20 --seed 42 -o instance.json
instance: 8 customers, capacity 20, depot (50.0, 50.0), total demand 29, min-vehicles lower bound 2
written to instance.json

$ vrp-lab solve instance.json --method savings --improve
instance: 8 customers, capacity 20, depot (50.0, 50.0), total demand 29, min-vehicles lower bound 2
method: savings+improve
total cost: 270.08
routes: 2 (min-vehicles lower bound: 2)
feasible: yes
  route 1: depot -> 8 -> 1 -> 4 -> 2 -> 5 -> 7 -> depot  (load 18)
  route 2: depot -> 3 -> 6 -> depot  (load 11)

$ vrp-lab compare instance.json
instance: 8 customers, capacity 20, depot (50.0, 50.0), total demand 29, min-vehicles lower bound 2

method                   cost  routes  feasible
-----------------------------------------------
nearest+improve        270.08       2       yes
savings+improve        270.08       2       yes
sweep+improve          270.08       2       yes
exact                  270.08       2       yes
```

### CLI reference

| Command | Description |
| --- | --- |
| `vrp-lab demo [--customers N] [--capacity Q] [--seed S] [--json]` | Seeded instance; raw vs. improved heuristics table plus the best routes. |
| `vrp-lab generate [--customers N] [--capacity Q] [--seed S] [--size L] [-o FILE]` | Print a random instance as JSON, or write it to `FILE`. |
| `vrp-lab solve INSTANCE.json [--method nearest\|savings\|sweep\|exact] [--improve] [--json]` | Solve one instance file. |
| `vrp-lab compare [INSTANCE.json] [--customers N] [--capacity Q] [--seed S] [--no-improve] [--json]` | All methods on a file, or on a generated instance when no file is given; includes `exact` when ≤ 8 customers. |

### Instance JSON format

```json
{
  "depot": [50.0, 50.0],
  "capacity": 20,
  "customers": [
    {"id": 1, "x": 63.94, "y": 2.5, "demand": 5},
    {"id": 2, "x": 24.49, "y": 13.95, "demand": 2},
    {"id": 3, "x": 67.67, "y": 89.22, "demand": 2}
  ]
}
```

`depot` is `[x, y]`, `capacity` is the vehicle capacity `Q`, and each
customer has a unique `id`, coordinates `x`/`y`, and a `demand` no larger
than `Q`. An optional `"max_vehicles"` field caps the number of routes
(enforced by the feasibility check and the exact solver).

### Library use

```python
from vrp_lab import generate_instance, solve, exact, compare

instance = generate_instance(num_customers=8, capacity=20, seed=42)

solution = solve(instance, method="savings", improve_flag=True)
print(solution.cost, solution.routes, solution.is_feasible())

optimum = exact(instance)          # provable optimum (<= 8 customers)
print("optimality gap:", solution.cost - optimum.cost)

for result in compare(instance):   # every method, exact included
    print(result.method, round(result.cost, 2), result.num_routes)
```

## How it works

- **Nearest neighbor** repeatedly extends the current route with the closest
  unvisited customer whose demand fits, opening a new route when none fits.
  Fast, but myopic.
- **Clarke–Wright savings** starts from one route per customer and merges
  route ends in decreasing savings order whenever the combined load fits —
  usually the strongest of the three constructors here.
- **Sweep** clusters customers by polar angle around the depot, which suits
  instances where customers surround the depot.
- **2-opt** reverses route segments to remove crossings; **relocate** moves
  a single customer between routes when that strictly reduces total cost.
  `improve()` alternates them to a local optimum.
- **Exact** enumerates the cheapest tour of every capacity-feasible subset
  and solves the resulting set-partitioning problem by DP over subsets —
  exponential, hence the 8-customer limit, but ideal as a benchmark.

## Project structure

```
vrp-lab/
├── README.md
├── LICENSE
├── pyproject.toml
├── vrp_lab/
│   ├── __init__.py    # public API re-exports
│   ├── __main__.py    # python -m vrp_lab
│   ├── core.py        # model, heuristics, local search, exact solver, JSON I/O
│   └── cli.py         # demo / solve / generate / compare subcommands
└── tests/
    ├── test_core.py   # model, solvers, local search, exact, JSON
    └── test_cli.py    # CLI subcommands and --json output
```

## Running the tests

```bash
python3 -m unittest discover -s tests
```

The suite covers hand-checkable geometry (customers on a line, a 3-4-5
triangle, capacity forcing route splits), savings merge order, 2-opt
uncrossing a route, relocate/improve never worsening a solution, the exact
solver against known optima, heuristics never beating the exact optimum,
feasibility of every solver on seeded instances, determinism, validation
errors, and JSON round-trips.

## Roadmap

- [ ] Or-opt and swap (exchange) neighbourhoods alongside relocate
- [ ] Sweep with multiple starting angles, keeping the best result
- [ ] Solomon-style insertion heuristic (I1) as a fourth constructor
- [ ] Optional route-duration / max-distance constraint
- [ ] Import/export for common benchmark formats (e.g. CVRPLIB `.vrp`)
- [ ] Simple SVG route plotting for generated instances

## License

MIT — see [LICENSE](LICENSE).
