import json
import math
import tempfile
import unittest
from pathlib import Path

from vrp_lab import (
    Customer,
    Instance,
    Solution,
    compare,
    distance,
    exact,
    generate_instance,
    improve,
    instance_from_dict,
    instance_to_dict,
    load_instance,
    nearest_neighbor,
    relocate,
    route_cost,
    route_load,
    save_instance,
    savings,
    solve,
    sweep,
    two_opt,
    two_opt_route,
)


def make(customers, capacity=10, depot=(0.0, 0.0), max_vehicles=None):
    """customers: list of (id, x, y, demand)."""
    return Instance(
        depot=depot,
        capacity=capacity,
        customers=tuple(Customer(*c) for c in customers),
        max_vehicles=max_vehicles,
    )


class TestModelAndCosts(unittest.TestCase):
    def test_route_cost_on_a_line(self):
        inst = make([(1, 3, 0, 1), (2, 4, 0, 1)])
        # depot->3 (3), 3->4 (1), 4->depot (4)
        self.assertAlmostEqual(route_cost(inst, [1, 2]), 8.0)

    def test_route_cost_single_customer_345_triangle(self):
        inst = make([(1, 3, 4, 1)])
        self.assertAlmostEqual(route_cost(inst, [1]), 10.0)  # 5 out + 5 back

    def test_route_cost_empty_route_is_zero(self):
        inst = make([(1, 3, 4, 1)])
        self.assertEqual(route_cost(inst, []), 0.0)

    def test_distance_depot_and_between_customers(self):
        inst = make([(1, 3, 0, 1), (2, 3, 4, 1)])
        self.assertAlmostEqual(distance(inst, None, 1), 3.0)
        self.assertAlmostEqual(distance(inst, 1, 2), 4.0)
        self.assertAlmostEqual(distance(inst, 1, 1), 0.0)

    def test_route_load(self):
        inst = make([(1, 1, 0, 3), (2, 2, 0, 4)])
        self.assertEqual(route_load(inst, [1, 2]), 7)

    def test_solution_cost_and_loads(self):
        inst = make([(1, 3, 0, 2), (2, -4, 0, 3)])
        sol = Solution(inst, ((1,), (2,)))
        self.assertAlmostEqual(sol.cost, 6.0 + 8.0)
        self.assertEqual(sol.loads, [2, 3])
        self.assertEqual(sol.num_routes, 2)
        self.assertTrue(sol.is_feasible())

    def test_empty_routes_are_dropped(self):
        inst = make([(1, 3, 0, 1)])
        sol = Solution(inst, ((), (1,), ()))
        self.assertEqual(sol.routes, ((1,),))

    def test_min_vehicles_lower_bound(self):
        inst = make([(1, 1, 0, 9), (2, 2, 0, 9), (3, 3, 0, 7)], capacity=10)
        self.assertEqual(inst.min_vehicles_lower_bound, 3)  # ceil(25/10)

    def test_min_vehicles_lower_bound_exact_multiple(self):
        inst = make([(1, 1, 0, 10), (2, 2, 0, 10)], capacity=10)
        self.assertEqual(inst.min_vehicles_lower_bound, 2)

    def test_min_vehicles_lower_bound_empty(self):
        self.assertEqual(make([]).min_vehicles_lower_bound, 0)


class TestValidation(unittest.TestCase):
    def test_nonpositive_capacity_rejected(self):
        with self.assertRaises(ValueError):
            make([(1, 1, 0, 1)], capacity=0)
        with self.assertRaises(ValueError):
            make([(1, 1, 0, 1)], capacity=-5)

    def test_demand_above_capacity_rejected(self):
        with self.assertRaises(ValueError):
            make([(1, 1, 0, 11)], capacity=10)

    def test_demand_equal_to_capacity_allowed(self):
        inst = make([(1, 1, 0, 10)], capacity=10)
        self.assertEqual(len(inst.customers), 1)

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            make([(1, 1, 0, 1), (1, 2, 0, 1)])

    def test_negative_demand_rejected(self):
        with self.assertRaises(ValueError):
            make([(1, 1, 0, -1)])

    def test_nonpositive_max_vehicles_rejected(self):
        with self.assertRaises(ValueError):
            make([(1, 1, 0, 1)], max_vehicles=0)

    def test_unknown_customer_lookup(self):
        with self.assertRaises(KeyError):
            make([(1, 1, 0, 1)]).customer(99)


class TestFeasibilityCheck(unittest.TestCase):
    def setUp(self):
        self.inst = make([(1, 1, 0, 6), (2, 2, 0, 6), (3, 3, 0, 1)])

    def test_missing_customer_reported(self):
        sol = Solution(self.inst, ((1,), (2,)))
        self.assertFalse(sol.is_feasible())
        self.assertTrue(any("not visited" in p for p in sol.problems()))

    def test_duplicate_customer_reported(self):
        sol = Solution(self.inst, ((1, 3), (2, 3)))
        self.assertFalse(sol.is_feasible())
        self.assertTrue(any("more than once" in p for p in sol.problems()))

    def test_overloaded_route_reported(self):
        sol = Solution(self.inst, ((1, 2), (3,)))  # load 12 > 10
        self.assertFalse(sol.is_feasible())
        self.assertTrue(any("exceeds capacity" in p for p in sol.problems()))

    def test_max_vehicles_reported(self):
        inst = make([(1, 1, 0, 6), (2, 2, 0, 6)], max_vehicles=1)
        sol = Solution(inst, ((1,), (2,)))
        self.assertFalse(sol.is_feasible())
        self.assertTrue(any("max_vehicles" in p for p in sol.problems()))

    def test_feasible_solution_has_no_problems(self):
        sol = Solution(self.inst, ((1, 3), (2,)))
        self.assertEqual(sol.problems(), [])


class TestConstructionHeuristics(unittest.TestCase):
    def test_nearest_neighbor_order(self):
        # From depot, customer 3 at (-1,0) is nearest; then 1, then 2.
        inst = make([(1, 5, 0, 1), (2, 6, 0, 1), (3, -1, 0, 1)])
        sol = nearest_neighbor(inst)
        self.assertEqual(sol.routes, ((3, 1, 2),))
        self.assertAlmostEqual(sol.cost, 1 + 6 + 1 + 6)

    def test_nearest_neighbor_starts_new_route_when_full(self):
        # 1 (demand 6), then 2 (6) does not fit but 3 (4) does.
        inst = make([(1, 1, 0, 6), (2, 2, 0, 6), (3, 3, 0, 4)])
        sol = nearest_neighbor(inst)
        self.assertEqual(sol.routes, ((1, 3), (2,)))
        self.assertAlmostEqual(sol.cost, (1 + 2 + 3) + (2 + 2))
        self.assertTrue(sol.is_feasible())

    def test_savings_merges_highest_saving_pair(self):
        # s(1,2) = 10 + 11 - 1 = 20 is by far the largest saving; after that
        # merge the route is full (5+5=10), so customer 3 stays alone.
        inst = make([(1, 10, 0, 5), (2, 11, 0, 5), (3, -10, 0, 5)])
        sol = savings(inst)
        self.assertEqual({frozenset(r) for r in sol.routes},
                         {frozenset({1, 2}), frozenset({3})})
        self.assertAlmostEqual(sol.cost, 22.0 + 20.0)

    def test_savings_respects_capacity(self):
        # Nobody can pair up: each demand 6, capacity 10.
        inst = make([(1, 10, 0, 6), (2, 11, 0, 6), (3, -10, 0, 6)])
        sol = savings(inst)
        self.assertEqual(sol.num_routes, 3)
        self.assertAlmostEqual(sol.cost, 20.0 + 22.0 + 20.0)
        self.assertTrue(sol.is_feasible())

    def test_sweep_packs_in_angular_order(self):
        # Angles: south(4) -90, east(1) 0, north(2) 90, west(3) 180 degrees.
        # Demand 4 each, capacity 10 -> two customers per route.
        inst = make([(1, 10, 0, 4), (2, 0, 10, 4), (3, -10, 0, 4), (4, 0, -10, 4)])
        sol = sweep(inst)
        self.assertEqual(sol.routes, ((4, 1), (2, 3)))
        self.assertTrue(sol.is_feasible())

    def test_all_heuristics_feasible_on_seeded_instances(self):
        for seed in range(5):
            inst = generate_instance(20, capacity=25, seed=seed)
            for solver in (nearest_neighbor, savings, sweep):
                sol = solver(inst)
                self.assertTrue(sol.is_feasible(), (seed, solver.__name__, sol.problems()))
                self.assertGreaterEqual(sol.num_routes, inst.min_vehicles_lower_bound)

    def test_heuristics_on_empty_instance(self):
        inst = make([])
        for solver in (nearest_neighbor, savings, sweep, exact):
            sol = solver(inst)
            self.assertEqual(sol.cost, 0.0)
            self.assertEqual(sol.routes, ())
            self.assertTrue(sol.is_feasible())

    def test_single_customer_all_methods(self):
        inst = make([(7, 3, 4, 2)])
        for method in ("nearest", "savings", "sweep", "exact"):
            sol = solve(inst, method)
            self.assertEqual(sol.routes, ((7,),))
            self.assertAlmostEqual(sol.cost, 10.0)

    def test_determinism(self):
        inst = generate_instance(15, capacity=20, seed=7)
        for solver in (nearest_neighbor, savings, sweep):
            self.assertEqual(solver(inst).routes, solver(inst).routes)


class TestLocalSearch(unittest.TestCase):
    def test_two_opt_uncrosses_route(self):
        # Square corners; order 1,3,2,4 crosses itself diagonally.
        inst = make([(1, 1, 1, 1), (2, 1, -1, 1), (3, -1, -1, 1), (4, -1, 1, 1)],
                    capacity=10)
        crossed = (1, 3, 2, 4)
        fixed = two_opt_route(inst, crossed)
        self.assertEqual(set(fixed), {1, 2, 3, 4})
        self.assertLess(route_cost(inst, fixed), route_cost(inst, crossed))
        # Optimal perimeter tour: 4 sides of 2 plus two depot legs of sqrt(2).
        self.assertAlmostEqual(route_cost(inst, fixed), 6.0 + 2 * math.sqrt(2))

    def test_two_opt_never_worsens(self):
        for seed in range(5):
            inst = generate_instance(16, capacity=20, seed=seed)
            sol = sweep(inst)
            self.assertLessEqual(two_opt(sol).cost, sol.cost + 1e-9)

    def test_relocate_fixes_bad_assignment(self):
        # East pair {1,2} and west pair {3,4} are mixed across routes.
        inst = make([(1, 10, 0, 5), (2, 11, 0, 5), (3, -10, 0, 5), (4, -11, 0, 5)],
                    capacity=15)
        bad = Solution(inst, ((1, 3), (2, 4)))
        self.assertAlmostEqual(bad.cost, 40.0 + 44.0)
        fixed = relocate(bad)
        self.assertLess(fixed.cost, bad.cost)
        self.assertTrue(fixed.is_feasible())

    def test_relocate_never_worsens_and_stays_feasible(self):
        for seed in range(5):
            inst = generate_instance(18, capacity=25, seed=seed)
            sol = nearest_neighbor(inst)
            moved = relocate(sol)
            self.assertLessEqual(moved.cost, sol.cost + 1e-9)
            self.assertTrue(moved.is_feasible())

    def test_improve_never_worsens(self):
        for seed in range(5):
            inst = generate_instance(18, capacity=25, seed=seed)
            for solver in (nearest_neighbor, savings, sweep):
                sol = solver(inst)
                better = improve(sol)
                self.assertLessEqual(better.cost, sol.cost + 1e-9)
                self.assertTrue(better.is_feasible())

    def test_improve_is_idempotent_in_cost(self):
        inst = generate_instance(14, capacity=20, seed=3)
        once = improve(savings(inst))
        twice = improve(once)
        self.assertAlmostEqual(once.cost, twice.cost)


class TestExactSolver(unittest.TestCase):
    def test_exact_square_optimum(self):
        # depot (0,0); (1,0), (1,1), (0,1): perimeter tour costs exactly 4.
        inst = make([(1, 1, 0, 1), (2, 1, 1, 1), (3, 0, 1, 1)])
        sol = exact(inst)
        self.assertAlmostEqual(sol.cost, 4.0)
        self.assertTrue(sol.is_feasible())

    def test_exact_capacity_forces_two_routes(self):
        inst = make([(1, 3, 0, 6), (2, 4, 0, 6)], capacity=10)
        sol = exact(inst)
        self.assertEqual(sol.num_routes, 2)
        self.assertAlmostEqual(sol.cost, 6.0 + 8.0)

    def test_exact_combines_when_capacity_allows(self):
        inst = make([(1, 3, 0, 4), (2, 4, 0, 4)], capacity=10)
        sol = exact(inst)
        self.assertEqual(sol.num_routes, 1)
        self.assertAlmostEqual(sol.cost, 8.0)  # 3 + 1 + 4

    def test_exact_rejects_large_instances(self):
        inst = generate_instance(9, capacity=50, seed=1)
        with self.assertRaises(ValueError):
            exact(inst)

    def test_exact_at_size_limit(self):
        inst = generate_instance(8, capacity=30, seed=1)
        sol = exact(inst)
        self.assertTrue(sol.is_feasible())

    def test_exact_respects_max_vehicles(self):
        inst = make([(1, 3, 0, 4), (2, 4, 0, 4), (3, -3, 0, 4)],
                    capacity=10, max_vehicles=2)
        sol = exact(inst)
        self.assertLessEqual(sol.num_routes, 2)
        self.assertTrue(sol.is_feasible())

    def test_exact_infeasible_max_vehicles_raises(self):
        inst = make([(1, 3, 0, 6), (2, 4, 0, 6)], capacity=10, max_vehicles=1)
        with self.assertRaises(ValueError):
            exact(inst)

    def test_heuristics_never_beat_exact(self):
        for seed in range(4):
            inst = generate_instance(8, capacity=20, seed=seed)
            optimum = exact(inst).cost
            for method in ("nearest", "savings", "sweep"):
                for flag in (False, True):
                    sol = solve(inst, method, improve_flag=flag)
                    self.assertGreaterEqual(sol.cost + 1e-9, optimum,
                                            (seed, method, flag))


class TestGenerationAndJson(unittest.TestCase):
    def test_generate_is_deterministic(self):
        a = generate_instance(10, capacity=30, seed=42)
        b = generate_instance(10, capacity=30, seed=42)
        self.assertEqual(a, b)

    def test_generate_different_seed_differs(self):
        a = generate_instance(10, capacity=30, seed=1)
        b = generate_instance(10, capacity=30, seed=2)
        self.assertNotEqual(a.customers, b.customers)

    def test_generate_shape_and_ranges(self):
        inst = generate_instance(12, capacity=30, seed=42)
        self.assertEqual(len(inst.customers), 12)
        self.assertEqual(inst.depot, (50.0, 50.0))
        self.assertEqual(inst.customer_ids, list(range(1, 13)))
        for c in inst.customers:
            self.assertTrue(0 <= c.x <= 100)
            self.assertTrue(0 <= c.y <= 100)
            self.assertTrue(1 <= c.demand <= 10)

    def test_generate_small_capacity_caps_demand(self):
        inst = generate_instance(10, capacity=3, seed=5)
        self.assertTrue(all(c.demand <= 3 for c in inst.customers))

    def test_generate_invalid_arguments(self):
        with self.assertRaises(ValueError):
            generate_instance(-1)
        with self.assertRaises(ValueError):
            generate_instance(5, capacity=0)
        with self.assertRaises(ValueError):
            generate_instance(5, capacity=10, max_demand=11)

    def test_json_round_trip_dict(self):
        inst = generate_instance(6, capacity=25, seed=9)
        restored = instance_from_dict(json.loads(json.dumps(instance_to_dict(inst))))
        self.assertEqual(restored.depot, inst.depot)
        self.assertEqual(restored.capacity, inst.capacity)
        self.assertEqual(restored.customers, inst.customers)

    def test_json_format_shape(self):
        data = instance_to_dict(make([(1, 1.5, 2.5, 3)], capacity=10, depot=(0, 0)))
        self.assertEqual(data["depot"], [0.0, 0.0])
        self.assertEqual(data["capacity"], 10)
        self.assertEqual(data["customers"],
                         [{"id": 1, "x": 1.5, "y": 2.5, "demand": 3}])
        self.assertNotIn("max_vehicles", data)

    def test_json_max_vehicles_round_trip(self):
        inst = make([(1, 1, 0, 1)], max_vehicles=3)
        restored = instance_from_dict(instance_to_dict(inst))
        self.assertEqual(restored.max_vehicles, 3)

    def test_save_and_load_file(self):
        inst = generate_instance(5, capacity=20, seed=11)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "instance.json"
            save_instance(inst, path)
            self.assertEqual(load_instance(path).customers, inst.customers)

    def test_invalid_json_dict_rejected(self):
        with self.assertRaises(ValueError):
            instance_from_dict({"capacity": 10})  # missing depot
        with self.assertRaises(ValueError):
            instance_from_dict({"depot": [0, 0], "capacity": 10,
                                "customers": [{"id": 1, "x": 1}]})


class TestDispatchAndCompare(unittest.TestCase):
    def test_solve_unknown_method(self):
        with self.assertRaises(ValueError):
            solve(make([(1, 1, 0, 1)]), "magic")

    def test_solve_improve_flag_labels_method(self):
        inst = generate_instance(10, capacity=20, seed=4)
        sol = solve(inst, "savings", improve_flag=True)
        self.assertEqual(sol.method, "savings+improve")
        self.assertLessEqual(sol.cost, solve(inst, "savings").cost + 1e-9)

    def test_compare_includes_exact_when_small(self):
        inst = generate_instance(6, capacity=20, seed=4)
        results = compare(inst)
        self.assertEqual([r.method for r in results],
                         ["nearest+improve", "savings+improve",
                          "sweep+improve", "exact"])

    def test_compare_skips_exact_when_large(self):
        inst = generate_instance(12, capacity=30, seed=4)
        results = compare(inst)
        self.assertEqual(len(results), 3)
        self.assertTrue(all(r.is_feasible() for r in results))

    def test_solution_to_dict(self):
        inst = make([(1, 3, 0, 2)])
        data = solve(inst, "savings").to_dict()
        self.assertEqual(data["routes"], [[1]])
        self.assertAlmostEqual(data["cost"], 6.0)
        self.assertTrue(data["feasible"])


if __name__ == "__main__":
    unittest.main()
