"""Core model and solvers for the Capacitated Vehicle Routing Problem (CVRP).

Pure standard library.  An instance has one depot, a set of customers with
demands, and a homogeneous fleet of vehicles with a common capacity.  Each
route starts and ends at the depot, each customer is visited exactly once,
and the total demand on a route must not exceed the vehicle capacity.  The
objective is to minimise total travelled (Euclidean) distance.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path
from typing import Iterable, Optional, Sequence

EPS = 1e-9
EXACT_MAX_CUSTOMERS = 8


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Customer:
    id: int
    x: float
    y: float
    demand: float


@dataclass(frozen=True)
class Instance:
    depot: tuple[float, float]
    capacity: float
    customers: tuple[Customer, ...] = ()
    max_vehicles: Optional[int] = None

    def __post_init__(self) -> None:
        # Normalise containers (frozen dataclass, so use object.__setattr__).
        object.__setattr__(self, "depot", (float(self.depot[0]), float(self.depot[1])))
        object.__setattr__(self, "customers", tuple(self.customers))
        if isinstance(self.capacity, float) and self.capacity.is_integer():
            object.__setattr__(self, "capacity", int(self.capacity))
        if self.capacity <= 0:
            raise ValueError("capacity must be positive")
        if self.max_vehicles is not None and self.max_vehicles <= 0:
            raise ValueError("max_vehicles must be positive when given")
        seen: set[int] = set()
        for c in self.customers:
            if c.id in seen:
                raise ValueError(f"duplicate customer id: {c.id}")
            seen.add(c.id)
            if c.demand < 0:
                raise ValueError(f"customer {c.id} has negative demand")
            if c.demand > self.capacity:
                raise ValueError(
                    f"customer {c.id} demand {c.demand} exceeds "
                    f"vehicle capacity {self.capacity}"
                )

    @property
    def customer_ids(self) -> list[int]:
        return [c.id for c in self.customers]

    def customer(self, cid: int) -> Customer:
        for c in self.customers:
            if c.id == cid:
                return c
        raise KeyError(f"unknown customer id: {cid}")

    @property
    def total_demand(self) -> float:
        return sum(c.demand for c in self.customers)

    @property
    def min_vehicles_lower_bound(self) -> int:
        """Valid lower bound on the number of routes: ceil(total demand / Q).

        This bounds the *vehicle count* only; it is not a distance bound.
        """
        if not self.customers:
            return 0
        return math.ceil(self.total_demand / self.capacity - EPS)


def euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _pos(instance: Instance, cid: Optional[int]) -> tuple[float, float]:
    """Position of a customer id, or of the depot when ``cid`` is None."""
    if cid is None:
        return instance.depot
    c = instance.customer(cid)
    return (c.x, c.y)


def distance(instance: Instance, a: Optional[int], b: Optional[int]) -> float:
    """Euclidean distance between two customers (``None`` means the depot)."""
    return euclidean(_pos(instance, a), _pos(instance, b))


def route_load(instance: Instance, route: Sequence[int]) -> float:
    return sum(instance.customer(cid).demand for cid in route)


def route_cost(instance: Instance, route: Sequence[int]) -> float:
    """Distance of depot -> customers in order -> depot (0 for empty)."""
    if not route:
        return 0.0
    total = distance(instance, None, route[0])
    for a, b in zip(route, route[1:]):
        total += distance(instance, a, b)
    total += distance(instance, route[-1], None)
    return total


@dataclass(frozen=True)
class Solution:
    instance: Instance
    routes: tuple[tuple[int, ...], ...] = ()
    method: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        # Drop empty routes; they carry no customers and cost nothing.
        object.__setattr__(
            self, "routes", tuple(tuple(r) for r in self.routes if r)
        )

    @property
    def cost(self) -> float:
        return sum(route_cost(self.instance, r) for r in self.routes)

    @property
    def loads(self) -> list[float]:
        return [route_load(self.instance, r) for r in self.routes]

    @property
    def num_routes(self) -> int:
        return len(self.routes)

    def problems(self) -> list[str]:
        """Human-readable list of feasibility violations (empty if feasible)."""
        issues: list[str] = []
        seen: list[int] = [cid for r in self.routes for cid in r]
        expected = set(self.instance.customer_ids)
        if len(seen) != len(set(seen)):
            dupes = sorted({c for c in seen if seen.count(c) > 1})
            issues.append(f"customers visited more than once: {dupes}")
        missing = sorted(expected - set(seen))
        if missing:
            issues.append(f"customers not visited: {missing}")
        unknown = sorted(set(seen) - expected)
        if unknown:
            issues.append(f"unknown customers in routes: {unknown}")
        for i, load in enumerate(self.loads):
            if load > self.instance.capacity + EPS:
                issues.append(
                    f"route {i} load {load} exceeds capacity "
                    f"{self.instance.capacity}"
                )
        if (
            self.instance.max_vehicles is not None
            and self.num_routes > self.instance.max_vehicles
        ):
            issues.append(
                f"{self.num_routes} routes exceed max_vehicles "
                f"{self.instance.max_vehicles}"
            )
        return issues

    def is_feasible(self) -> bool:
        return not self.problems()

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "cost": round(self.cost, 6),
            "num_routes": self.num_routes,
            "routes": [list(r) for r in self.routes],
            "loads": self.loads,
            "feasible": self.is_feasible(),
        }


# --------------------------------------------------------------------------
# Construction heuristics
# --------------------------------------------------------------------------

def nearest_neighbor(instance: Instance) -> Solution:
    """Greedy construction: always drive to the nearest feasible customer.

    When no unvisited customer fits in the current vehicle, return to the
    depot and start a new route.  Ties are broken by customer id, so the
    result is deterministic.
    """
    unvisited = set(instance.customer_ids)
    routes: list[list[int]] = []
    while unvisited:
        route: list[int] = []
        load = 0.0
        current: Optional[int] = None
        while True:
            candidates = [
                cid
                for cid in unvisited
                if load + instance.customer(cid).demand <= instance.capacity + EPS
            ]
            if not candidates:
                break
            nxt = min(
                candidates,
                key=lambda cid: (distance(instance, current, cid), cid),
            )
            route.append(nxt)
            load += instance.customer(nxt).demand
            unvisited.remove(nxt)
            current = nxt
        routes.append(route)
    return Solution(instance, tuple(tuple(r) for r in routes), method="nearest")


def savings(instance: Instance) -> Solution:
    """Clarke--Wright parallel savings heuristic.

    Start with one route per customer.  Merging the ends of two routes that
    contain customers ``i`` and ``j`` saves
    ``s(i, j) = d(depot, i) + d(depot, j) - d(i, j)``; merges are applied in
    decreasing savings order whenever both customers sit at a route end, the
    routes differ, and the combined load fits the capacity.
    """
    routes: list[list[int]] = [[cid] for cid in instance.customer_ids]

    def route_index(cid: int) -> int:
        for idx, r in enumerate(routes):
            if cid in r:
                return idx
        raise KeyError(cid)  # pragma: no cover - internal invariant

    pairs: list[tuple[float, int, int]] = []
    ids = instance.customer_ids
    for pos, i in enumerate(ids):
        for j in ids[pos + 1:]:
            s = (
                distance(instance, None, i)
                + distance(instance, None, j)
                - distance(instance, i, j)
            )
            pairs.append((s, i, j))
    # Largest saving first; id tie-break keeps it deterministic.
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))

    for _s, i, j in pairs:
        ri, rj = route_index(i), route_index(j)
        if ri == rj:
            continue
        route_i, route_j = routes[ri], routes[rj]
        if i not in (route_i[0], route_i[-1]):
            continue
        if j not in (route_j[0], route_j[-1]):
            continue
        if (
            route_load(instance, route_i) + route_load(instance, route_j)
            > instance.capacity + EPS
        ):
            continue
        # Orient so that i is at the end of its route and j at the start of
        # its route, then concatenate.
        if route_i[0] == i and len(route_i) > 1:
            route_i = route_i[::-1]
        if route_j[-1] == j and len(route_j) > 1:
            route_j = route_j[::-1]
        merged = route_i + route_j
        for idx in sorted((ri, rj), reverse=True):
            del routes[idx]
        routes.append(merged)
    # Stable, readable ordering of the final routes.
    routes.sort(key=lambda r: min(r))
    return Solution(instance, tuple(tuple(r) for r in routes), method="savings")


def sweep(instance: Instance) -> Solution:
    """Sweep heuristic: sort by polar angle around the depot, then pack.

    Customers are taken in angular order and appended to the current route
    while they fit; otherwise a new route is started.  Within a route the
    angular order is kept (apply :func:`improve` for 2-opt polish).
    """
    dx, dy = instance.depot

    def angle(cid: int) -> float:
        c = instance.customer(cid)
        return math.atan2(c.y - dy, c.x - dx)

    ordered = sorted(instance.customer_ids, key=lambda cid: (angle(cid), cid))
    routes: list[list[int]] = []
    route: list[int] = []
    load = 0.0
    for cid in ordered:
        demand = instance.customer(cid).demand
        if route and load + demand > instance.capacity + EPS:
            routes.append(route)
            route, load = [], 0.0
        route.append(cid)
        load += demand
    if route:
        routes.append(route)
    return Solution(instance, tuple(tuple(r) for r in routes), method="sweep")


# --------------------------------------------------------------------------
# Local search
# --------------------------------------------------------------------------

def two_opt_route(instance: Instance, route: Sequence[int]) -> tuple[int, ...]:
    """Best-improvement intra-route 2-opt until no reversal helps."""
    best = list(route)
    if len(best) < 3:
        # With <3 customers every order has the same depot-return cost only
        # for 2; a single customer is trivial.  Nothing to do either way.
        return tuple(best)
    improved = True
    while improved:
        improved = False
        best_cost = route_cost(instance, best)
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                candidate = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                cost = route_cost(instance, candidate)
                if cost < best_cost - EPS:
                    best, best_cost, improved = candidate, cost, True
    return tuple(best)


def two_opt(solution: Solution) -> Solution:
    routes = tuple(two_opt_route(solution.instance, r) for r in solution.routes)
    return Solution(solution.instance, routes, method=solution.method)


def relocate(solution: Solution) -> Solution:
    """Inter-route relocate local search (best improvement).

    Repeatedly moves a single customer to the best insertion position in a
    *different* route when that strictly reduces total cost and keeps the
    receiving route within capacity.  Never worsens the solution.
    """
    instance = solution.instance
    routes: list[list[int]] = [list(r) for r in solution.routes]
    while True:
        best_gain = EPS
        best_move: Optional[tuple[int, int, int, int]] = None  # src, pos, dst, ins
        for src in range(len(routes)):
            for pos, cid in enumerate(routes[src]):
                demand = instance.customer(cid).demand
                remaining = routes[src][:pos] + routes[src][pos + 1:]
                removal_gain = route_cost(instance, routes[src]) - route_cost(
                    instance, remaining
                )
                for dst in range(len(routes)):
                    if dst == src:
                        continue
                    if route_load(instance, routes[dst]) + demand > (
                        instance.capacity + EPS
                    ):
                        continue
                    base = route_cost(instance, routes[dst])
                    for ins in range(len(routes[dst]) + 1):
                        candidate = routes[dst][:ins] + [cid] + routes[dst][ins:]
                        gain = removal_gain - (route_cost(instance, candidate) - base)
                        if gain > best_gain:
                            best_gain = gain
                            best_move = (src, pos, dst, ins)
        if best_move is None:
            break
        src, pos, dst, ins = best_move
        cid = routes[src].pop(pos)
        routes[dst].insert(ins, cid)
        routes = [r for r in routes if r]
    return Solution(
        instance, tuple(tuple(r) for r in routes), method=solution.method
    )


def improve(solution: Solution) -> Solution:
    """Alternate 2-opt and relocate until neither improves the cost."""
    current = solution
    while True:
        candidate = relocate(two_opt(current))
        if candidate.cost < current.cost - EPS:
            current = candidate
        else:
            # Keep the (possibly equal-cost) polished routes.
            return candidate if candidate.cost <= current.cost + EPS else current


# --------------------------------------------------------------------------
# Exact solver (small instances only)
# --------------------------------------------------------------------------

def exact(instance: Instance) -> Solution:
    """Provably optimal solution by set partitioning over subsets.

    For every capacity-feasible subset the cheapest depot tour is found by
    permutation, then a DP over subsets picks the cheapest partition
    (respecting ``max_vehicles`` when set).  Exponential, so limited to
    :data:`EXACT_MAX_CUSTOMERS` customers; larger instances raise
    ``ValueError``.  Intended as a benchmark for the heuristics.
    """
    ids = instance.customer_ids
    n = len(ids)
    if n > EXACT_MAX_CUSTOMERS:
        raise ValueError(
            f"exact solver supports at most {EXACT_MAX_CUSTOMERS} customers, "
            f"got {n}"
        )
    if n == 0:
        return Solution(instance, (), method="exact")

    # Best tour (cost, order) for every non-empty feasible subset (bitmask).
    best_tour: dict[int, tuple[float, tuple[int, ...]]] = {}
    for mask in range(1, 1 << n):
        subset = [ids[k] for k in range(n) if mask >> k & 1]
        if route_load(instance, subset) > instance.capacity + EPS:
            continue
        best_cost, best_order = math.inf, tuple(subset)
        for order in permutations(subset):
            cost = route_cost(instance, order)
            if cost < best_cost - EPS:
                best_cost, best_order = cost, order
        best_tour[mask] = (best_cost, best_order)

    max_routes = instance.max_vehicles if instance.max_vehicles else n
    full = (1 << n) - 1
    # dp[mask] = (cost, routes_used, chosen_submask) covering exactly mask.
    dp: dict[int, tuple[float, int, int]] = {0: (0.0, 0, 0)}
    for mask in range(full + 1):
        if mask not in dp:
            continue
        cost_so_far, used, _ = dp[mask]
        if used >= max_routes:
            continue
        remaining = full & ~mask
        sub = remaining
        while sub:
            if sub in best_tour:
                new_mask = mask | sub
                new_cost = cost_so_far + best_tour[sub][0]
                if new_mask not in dp or new_cost < dp[new_mask][0] - EPS:
                    dp[new_mask] = (new_cost, used + 1, sub)
            sub = (sub - 1) & remaining
    if full not in dp:
        raise ValueError(
            "no feasible solution exists (check max_vehicles / capacity)"
        )
    routes: list[tuple[int, ...]] = []
    mask = full
    while mask:
        _cost, _used, sub = dp[mask]
        routes.append(best_tour[sub][1])
        mask &= ~sub
    routes.sort(key=lambda r: min(r))
    return Solution(instance, tuple(routes), method="exact")


# --------------------------------------------------------------------------
# Dispatch, generation, JSON I/O
# --------------------------------------------------------------------------

METHODS = ("nearest", "savings", "sweep", "exact")
_SOLVERS = {
    "nearest": nearest_neighbor,
    "savings": savings,
    "sweep": sweep,
    "exact": exact,
}


def solve(instance: Instance, method: str = "savings", improve_flag: bool = False) -> Solution:
    if method not in _SOLVERS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    solution = _SOLVERS[method](instance)
    if improve_flag and method != "exact":
        solution = improve(solution)
        solution = Solution(instance, solution.routes, method=f"{method}+improve")
    return solution


def compare(instance: Instance, improve_flag: bool = True) -> list[Solution]:
    """Run every heuristic (plus exact when small enough), cheapest last."""
    results = [
        solve(instance, m, improve_flag=improve_flag)
        for m in ("nearest", "savings", "sweep")
    ]
    if len(instance.customers) <= EXACT_MAX_CUSTOMERS:
        results.append(exact(instance))
    return results


def generate_instance(
    num_customers: int = 12,
    capacity: float = 30,
    seed: int = 42,
    size: float = 100.0,
    max_demand: Optional[int] = None,
) -> Instance:
    """Seeded random instance: depot at the centre, customers uniform in a
    ``size`` x ``size`` square, integer demands in ``[1, max_demand]``."""
    if num_customers < 0:
        raise ValueError("num_customers must be non-negative")
    if capacity <= 0:
        raise ValueError("capacity must be positive")
    if size <= 0:
        raise ValueError("size must be positive")
    demand_cap = int(max_demand) if max_demand is not None else min(10, int(capacity))
    if demand_cap < 1:
        raise ValueError("max_demand must be at least 1")
    if demand_cap > capacity:
        raise ValueError("max_demand must not exceed capacity")
    rng = random.Random(seed)
    customers = tuple(
        Customer(
            id=i + 1,
            x=round(rng.uniform(0, size), 2),
            y=round(rng.uniform(0, size), 2),
            demand=rng.randint(1, demand_cap),
        )
        for i in range(num_customers)
    )
    return Instance(
        depot=(size / 2, size / 2), capacity=capacity, customers=customers
    )


def instance_to_dict(instance: Instance) -> dict:
    data: dict = {
        "depot": [instance.depot[0], instance.depot[1]],
        "capacity": instance.capacity,
        "customers": [
            {"id": c.id, "x": c.x, "y": c.y, "demand": c.demand}
            for c in instance.customers
        ],
    }
    if instance.max_vehicles is not None:
        data["max_vehicles"] = instance.max_vehicles
    return data


def instance_from_dict(data: dict) -> Instance:
    try:
        depot = data["depot"]
        capacity = data["capacity"]
        customers = tuple(
            Customer(
                id=int(c["id"]),
                x=float(c["x"]),
                y=float(c["y"]),
                demand=float(c["demand"]) if float(c["demand"]) % 1 else int(float(c["demand"])),
            )
            for c in data.get("customers", [])
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid instance JSON: {exc}") from exc
    return Instance(
        depot=(float(depot[0]), float(depot[1])),
        capacity=capacity,
        customers=customers,
        max_vehicles=data.get("max_vehicles"),
    )


def load_instance(path: str | Path) -> Instance:
    with open(path, "r", encoding="utf-8") as fh:
        return instance_from_dict(json.load(fh))


def save_instance(instance: Instance, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(instance_to_dict(instance), fh, indent=2)
        fh.write("\n")
