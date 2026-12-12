"""
search_navigation.py
====================
MODULE 6 - SEARCH & NAVIGATION

Computes routes on the predefined campus map.

Operational policy (as required by the project brief):
    - Fewest_Stops      (unweighted problem) -> BFS
    - Shortest_Distance (weighted problem)   -> A*  when a suitable heuristic
                                                    is available
                                             -> UCS as the fallback when no
                                                    suitable heuristic exists

Why the heuristic needs care:
    The obvious heuristic is the straight-line distance between coordinates.
    On this map it is NOT admissible: Main_Gate (0,4) and Bus_Stop (0,1) are
    3 units apart in a straight line but the path between them costs only 1,
    so the heuristic would over-estimate. We therefore scale the straight-line
    distance by the smallest "cost / straight-line length" ratio of any edge
    (1/3 on this map). The scaled heuristic never over-estimates, so A* stays
    optimal. If a heuristic fails the consistency check, the policy falls
    back to UCS.

For demonstration and comparison the module also contains DFS, DLS, IDS,
Greedy Best-First, Bidirectional BFS and RBFS.

Every algorithm also records the ORDER in which it explored the places, so
the visual map (campus_map_view.py) can replay the search step by step.
"""

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from typing import List

import campus_data as data


class SearchError(Exception):
    """Raised when a route cannot even be attempted (for example unknown place)."""


@dataclass
class SearchResult:
    """Outcome of one search algorithm run."""

    algorithm: str
    found: bool
    path: List[str] = field(default_factory=list)
    cost: float = 0.0          # sum of edge weights along the path
    stops: int = 0             # number of edges (hops) along the path
    nodes_expanded: int = 0    # how much work the algorithm did
    note: str = ""
    expanded_order: List[str] = field(default_factory=list)   # places in the order explored


def build_graph(edges, locations):
    """
    Build the adjacency structure {place: {neighbour: cost}} from the list of
    undirected edges. Every location gets an entry even if it has no edge.
    """
    graph = {location: {} for location in locations}
    for place_a, place_b, cost in edges:
        if cost <= 0:
            raise SearchError("Edge {}-{} must have a positive cost.".format(place_a, place_b))
        graph.setdefault(place_a, {})[place_b] = cost
        graph.setdefault(place_b, {})[place_a] = cost
    return graph


# The campus graph used by every algorithm in this module.
GRAPH = build_graph(data.CAMPUS_EDGES, data.CAMPUS_COORDINATES)


def straight_line_distance(place_a, place_b):
    """Euclidean distance between the map coordinates of two places."""
    x1, y1 = data.CAMPUS_COORDINATES[place_a]
    x2, y2 = data.CAMPUS_COORDINATES[place_b]
    return math.hypot(x1 - x2, y1 - y2)


def compute_heuristic_scale():
    """
    Find the largest factor k such that k * straight_line_distance is a
    consistent heuristic: the minimum of (edge cost / straight-line length)
    over all edges, capped at 1.
    """
    ratios = []
    for place_a, place_b, cost in data.CAMPUS_EDGES:
        length = straight_line_distance(place_a, place_b)
        if length > 0:
            ratios.append(cost / length)
    return min(1.0, min(ratios)) if ratios else 1.0


# Scale factor that makes the straight-line heuristic safe on this map (1/3).
HEURISTIC_SCALE = compute_heuristic_scale()


def heuristic(place, goal, scale=None):
    """
    Estimated remaining cost from 'place' to 'goal':
    straight-line distance multiplied by the safe scale factor.
    Passing scale=1.0 gives the raw (unsafe) straight-line distance.
    """
    if scale is None:
        scale = HEURISTIC_SCALE
    return scale * straight_line_distance(place, goal)


def heuristic_is_available(goal):
    """A heuristic exists only if every place (and the goal) has coordinates."""
    return goal in data.CAMPUS_COORDINATES and all(
        place in data.CAMPUS_COORDINATES for place in GRAPH)


def heuristic_is_consistent(goal, scale=None):
    """
    Check the consistency condition  |h(a) - h(b)| <= cost(a, b)  on every
    edge for the given goal. A consistent heuristic is also admissible, which
    guarantees that A* returns the optimal route.
    Returns (True, "") or (False, description of the first violating edge).
    """
    for place_a, place_b, cost in data.CAMPUS_EDGES:
        difference = abs(heuristic(place_a, goal, scale) - heuristic(place_b, goal, scale))
        if difference > cost + 1e-9:
            return False, "edge {}-{} costs {} but the heuristic changes by {:.2f}".format(
                place_a, place_b, cost, difference)
    return True, ""


def path_cost(path):
    """Total walking cost of a path (sum of the weights of its edges)."""
    return sum(GRAPH[path[index]][path[index + 1]] for index in range(len(path) - 1))


def _check_places(start, goal):
    """Make sure both ends of the route exist on the campus map."""
    for place in (start, goal):
        if place not in GRAPH:
            raise SearchError("'{}' is not a location on the campus map.".format(place))


def _make_result(algorithm, path, order, note=""):
    """
    Wrap a found path (or None) into a SearchResult.
    'order' is the list of places in the order the algorithm expanded them;
    its length is the amount of work the algorithm did.
    """
    if not path:
        return SearchResult(algorithm, False, [], 0.0, 0, len(order),
                            note or "no route found", list(order))
    return SearchResult(algorithm, True, list(path), path_cost(path), len(path) - 1,
                        len(order), note, list(order))


def _rebuild_path(parents, goal):
    """Follow parent links backwards from the goal to recover the path."""
    path = []
    place = goal
    while place is not None:
        path.append(place)
        place = parents[place]
    path.reverse()
    return path


# ---------------------------------------------------------------------------
# UNINFORMED SEARCH
# ---------------------------------------------------------------------------

def breadth_first_search(start, goal):
    """
    BFS: explores the map level by level, so the first time the goal is
    reached the path has the FEWEST stops. Used for unweighted route problems.
    """
    _check_places(start, goal)
    frontier = deque([start])
    parents = {start: None}
    order = []
    while frontier:
        place = frontier.popleft()
        if place == goal:
            return _make_result("BFS", _rebuild_path(parents, goal), order)
        order.append(place)
        for neighbour in sorted(GRAPH[place]):
            if neighbour not in parents:
                parents[neighbour] = place
                frontier.append(neighbour)
    return _make_result("BFS", None, order)


def depth_first_search(start, goal):
    """
    DFS: always goes deeper first. Finds A route quickly but usually not the
    best one. Included for comparison only.
    """
    _check_places(start, goal)
    stack = [(start, [start])]
    visited = set()
    order = []
    while stack:
        place, path = stack.pop()
        if place == goal:
            return _make_result("DFS", path, order)
        if place in visited:
            continue
        visited.add(place)
        order.append(place)
        for neighbour in sorted(GRAPH[place], reverse=True):
            if neighbour not in visited:
                stack.append((neighbour, path + [neighbour]))
    return _make_result("DFS", None, order)


def depth_limited_search(start, goal, limit):
    """
    DLS: depth-first search that refuses to go deeper than 'limit' edges.
    The note of the result says whether the search was cut off by the limit.
    """
    _check_places(start, goal)
    order = []

    def explore(place, path, depth_left):
        """Recursive helper: returns a path, the word 'cutoff', or None."""
        if place == goal:
            return path
        if depth_left == 0:
            return "cutoff"
        order.append(place)
        cut_off_below = False
        for neighbour in sorted(GRAPH[place]):
            if neighbour in path:
                continue
            outcome = explore(neighbour, path + [neighbour], depth_left - 1)
            if outcome == "cutoff":
                cut_off_below = True
            elif outcome is not None:
                return outcome
        return "cutoff" if cut_off_below else None

    outcome = explore(start, [start], limit)
    name = "DLS (limit {})".format(limit)
    if outcome == "cutoff":
        return _make_result(name, None, order, "cut off by the depth limit")
    return _make_result(name, outcome, order)


def iterative_deepening_search(start, goal):
    """
    IDS: runs DLS with limit 0, 1, 2, ... until the goal is found.
    Combines the small memory of DFS with the fewest-stops answer of BFS.
    """
    _check_places(start, goal)
    total_order = []
    for limit in range(len(GRAPH)):
        result = depth_limited_search(start, goal, limit)
        total_order.extend(result.expanded_order)
        if result.found:
            return _make_result("IDS", result.path, total_order,
                                "goal found at depth limit {}".format(limit))
        if result.note != "cut off by the depth limit":
            break
    return _make_result("IDS", None, total_order)


def bidirectional_search(start, goal):
    """
    Bidirectional BFS: searches forward from the start and backward from the
    goal at the same time and stops when the two searches meet.
    Returns a fewest-stops path, usually after expanding fewer places.
    """
    _check_places(start, goal)
    if start == goal:
        return _make_result("Bidirectional BFS", [start], [])

    parents = {"forward": {start: None}, "backward": {goal: None}}
    depths = {"forward": {start: 0}, "backward": {goal: 0}}
    frontiers = {"forward": [start], "backward": [goal]}
    order = []
    side = "forward"

    while frontiers["forward"] and frontiers["backward"]:
        other = "backward" if side == "forward" else "forward"
        next_frontier = []
        best_meeting = None
        for place in frontiers[side]:
            order.append(place)
            for neighbour in sorted(GRAPH[place]):
                if neighbour not in parents[side]:
                    parents[side][neighbour] = place
                    depths[side][neighbour] = depths[side][place] + 1
                    next_frontier.append(neighbour)
                if neighbour in parents[other]:
                    total = depths[side][neighbour] + depths[other][neighbour]
                    if best_meeting is None or total < best_meeting[0]:
                        best_meeting = (total, neighbour)
        if best_meeting is not None:
            meeting_place = best_meeting[1]
            first_half = _rebuild_path(parents["forward"], meeting_place)
            second_half = _rebuild_path(parents["backward"], meeting_place)
            second_half.reverse()
            return _make_result("Bidirectional BFS", first_half + second_half[1:], order,
                                "searches met at {}".format(meeting_place))
        frontiers[side] = next_frontier
        side = other
    return _make_result("Bidirectional BFS", None, order)


# ---------------------------------------------------------------------------
# COST-BASED AND INFORMED SEARCH
# ---------------------------------------------------------------------------

def _priority_search(start, goal, algorithm, cost_weight, heuristic_weight):
    """
    Shared engine of UCS, Greedy and A*. The frontier is ordered by

        priority = cost_weight * g(n) + heuristic_weight * h(n)

        UCS    : g only      (cost_weight 1, heuristic_weight 0)
        Greedy : h only      (cost_weight 0, heuristic_weight 1)
        A*     : g + h       (cost_weight 1, heuristic_weight 1)
    """
    _check_places(start, goal)
    frontier = [(heuristic_weight * heuristic(start, goal), start)]
    best_cost = {start: 0}
    parents = {start: None}
    closed = set()
    order = []
    while frontier:
        _, place = heapq.heappop(frontier)
        if place in closed:
            continue
        if place == goal:
            return _make_result(algorithm, _rebuild_path(parents, goal), order)
        closed.add(place)
        order.append(place)
        for neighbour in sorted(GRAPH[place]):
            if neighbour in closed:
                continue
            new_cost = best_cost[place] + GRAPH[place][neighbour]
            if neighbour not in best_cost or new_cost < best_cost[neighbour]:
                best_cost[neighbour] = new_cost
                parents[neighbour] = place
                priority = cost_weight * new_cost + heuristic_weight * heuristic(neighbour, goal)
                heapq.heappush(frontier, (priority, neighbour))
    return _make_result(algorithm, None, order)


def uniform_cost_search(start, goal):
    """
    UCS: always expands the cheapest path found so far. Optimal for weighted
    graphs without needing any heuristic (the policy's safe fallback).
    """
    return _priority_search(start, goal, "UCS", 1, 0)


def greedy_best_first_search(start, goal):
    """
    Greedy Best-First: always expands the place that LOOKS closest to the
    goal. Fast but not guaranteed optimal. Included for comparison only.
    """
    return _priority_search(start, goal, "Greedy Best-First", 0, 1)


def a_star_search(start, goal):
    """
    A*: orders the frontier by f(n) = g(n) + h(n). With the scaled (consistent)
    heuristic it returns the optimal route while expanding fewer places than UCS.
    """
    return _priority_search(start, goal, "A*", 1, 1)


def recursive_best_first_search(start, goal):
    """
    RBFS: best-first search in linear memory. It follows the best path and
    remembers the f-value of the best alternative; when the current path
    becomes worse than that alternative it backs up and switches.
    """
    _check_places(start, goal)
    order = []

    def successor_rank(item):
        """Sort key for successors: lowest f-value first, then place name."""
        return (item[0], item[1])

    def explore(place, path, cost_so_far, f_value, f_limit):
        """Recursive helper: returns (path or None, updated f-value)."""
        if place == goal:
            return path, f_value
        order.append(place)
        successors = []
        for neighbour in sorted(GRAPH[place]):
            if neighbour in path:
                continue
            new_cost = cost_so_far + GRAPH[place][neighbour]
            successors.append([max(new_cost + heuristic(neighbour, goal), f_value),
                               neighbour, new_cost])
        if not successors:
            return None, math.inf
        while True:
            successors.sort(key=successor_rank)
            best = successors[0]
            if best[0] > f_limit or best[0] == math.inf:
                return None, best[0]
            alternative = successors[1][0] if len(successors) > 1 else math.inf
            outcome, best[0] = explore(best[1], path + [best[1]], best[2], best[0],
                                       min(f_limit, alternative))
            if outcome is not None:
                return outcome, best[0]

    outcome, _ = explore(start, [start], 0, heuristic(start, goal), math.inf)
    return _make_result("RBFS", outcome, order)


# ---------------------------------------------------------------------------
# OPERATIONAL POLICY + COMPARISON
# ---------------------------------------------------------------------------

def select_algorithm(route_mode, goal, heuristic_scale=None, use_heuristic=True):
    """
    Apply the project's search policy and return (algorithm name, reason).

        Fewest_Stops                         -> BFS
        Shortest_Distance + good heuristic   -> A*
        Shortest_Distance + no/bad heuristic -> UCS (fallback)
    """
    if route_mode == "Fewest_Stops":
        return "BFS", "the route problem is unweighted (fewest stops), so BFS is used"
    if not use_heuristic or not heuristic_is_available(goal):
        return "UCS", "the route problem is weighted but no heuristic is available, " \
                      "so UCS is used as the fallback"
    consistent, violation = heuristic_is_consistent(goal, heuristic_scale)
    if not consistent:
        return "UCS", "the route problem is weighted but the heuristic is not suitable " \
                      "({}), so UCS is used as the fallback".format(violation)
    return "A*", "the route problem is weighted and a consistent heuristic is available " \
                 "(straight-line distance x {:.3f}), so A* is used".format(HEURISTIC_SCALE)


def find_route(source, destination, route_mode="Shortest_Distance"):
    """
    Operational entry point used by the Request Router.
    Chooses the algorithm with the policy, runs it and returns a dictionary
    with the SearchResult plus the reason for the choice.
    """
    _check_places(source, destination)
    if route_mode not in data.ROUTE_MODES:
        raise SearchError("Unknown route mode '{}'.".format(route_mode))

    algorithm, reason = select_algorithm(route_mode, destination)
    if algorithm == "BFS":
        result = breadth_first_search(source, destination)
    elif algorithm == "A*":
        result = a_star_search(source, destination)
    else:
        result = uniform_cost_search(source, destination)

    return {
        "source": source,
        "destination": destination,
        "route_mode": route_mode,
        "graph_type": "unweighted" if route_mode == "Fewest_Stops" else "weighted",
        "algorithm": algorithm,
        "reason": reason,
        "result": result,
    }


def compare_algorithms(source, destination, depth_limit=4):
    """
    Run every search algorithm on the same route and return the list of
    results, used by the comparison demo and by the automated tests.
    """
    _check_places(source, destination)
    return [
        breadth_first_search(source, destination),
        depth_first_search(source, destination),
        depth_limited_search(source, destination, depth_limit),
        iterative_deepening_search(source, destination),
        bidirectional_search(source, destination),
        uniform_cost_search(source, destination),
        greedy_best_first_search(source, destination),
        a_star_search(source, destination),
        recursive_best_first_search(source, destination),
    ]
