"""
csp_scheduler.py
================
MODULE 5 - CSP SCHEDULER

Assigns a TIME SLOT and a ROOM to the session of a project group, without
breaking any constraint. It runs only AFTER the Logic / KB module has allowed
the request.

The scheduling problem (from the CSP diagram of the project):
    Variables   : G1 .. G6            (one session per project group)
    Domain      : Slot 1, Slot 2, Slot 3
    Constraints : G1!=G2, G1!=G4, G2!=G4, G3!=G5, G3!=G6, G5!=G6
                  G1!=G3 (examiner clash), G2!=G5 (supervisor clash)
                  G4 < G3 (precedence: G4 must be scheduled before G3)

Solved in two stages with the same generic solver:
    Stage 1  time slots - the constraint graph above
    Stage 2  rooms      - two sessions in the same slot may not share a room

Solver techniques:
    Backtracking search
    MRV  (Minimum Remaining Values)   - pick the most restricted variable
    DH   (Degree Heuristic)           - tie-break: most constraints on others
    LCV  (Least Constraining Value)   - try the value that blocks the fewest
    FC   (Forward Checking)           - prune neighbours' domains early

The ANN priority only influences WHICH free slot is preferred (an urgent
request gets the earliest feasible slot). It can never break a constraint.
"""

import campus_data as data


class SchedulingError(Exception):
    """Raised when the scheduler is asked something it cannot work with."""


# ---------------------------------------------------------------------------
# GENERIC CSP MODEL AND SOLVER
# ---------------------------------------------------------------------------

class ConstraintProblem:
    """A constraint satisfaction problem with binary constraints."""

    def __init__(self, variables, domains, constraints):
        """
        variables   : list of variable names
        domains     : {variable: list of allowed values}
        constraints : list of (variable A, variable B, check, label) where
                      check(value of A, value of B) is True when the pair is allowed
        """
        self.variables = list(variables)
        self.domains = {variable: list(domains[variable]) for variable in self.variables}
        self.constraints = list(constraints)
        self.neighbours = {variable: [] for variable in self.variables}
        for variable_a, variable_b, check, label in self.constraints:
            if variable_a not in self.neighbours or variable_b not in self.neighbours:
                raise SchedulingError("Constraint '{}' uses an unknown variable.".format(label))
            self.neighbours[variable_a].append((variable_b, check, label))
            self.neighbours[variable_b].append((variable_a, self._reversed(check), label))

    @staticmethod
    def _reversed(check):
        """Return the same constraint with its two arguments swapped."""
        def swapped(value_b, value_a):
            """Check the original constraint from the other variable's side."""
            return check(value_a, value_b)
        return swapped

    def violations(self, assignment):
        """Return the labels of every constraint broken by a complete assignment."""
        broken = []
        for variable_a, variable_b, check, label in self.constraints:
            if variable_a in assignment and variable_b in assignment:
                if not check(assignment[variable_a], assignment[variable_b]):
                    broken.append("{} ({} , {})".format(label, variable_a, variable_b))
        return broken


class BacktrackingSolver:
    """Backtracking search with optional MRV, Degree, LCV and Forward Checking."""

    def __init__(self, problem, use_mrv=True, use_degree=True, use_lcv=True,
                 use_forward_checking=True):
        """Remember the problem and which heuristics are switched on."""
        self.problem = problem
        self.use_mrv = use_mrv
        self.use_degree = use_degree
        self.use_lcv = use_lcv
        self.use_forward_checking = use_forward_checking
        self.stats = {"assignments": 0, "backtracks": 0, "pruned_values": 0,
                      "constraint_checks": 0}
        self.order = []          # order in which variables were first assigned

    def solve(self):
        """Run the search. Returns a complete assignment, or None if none exists."""
        domains = {variable: list(values) for variable, values in self.problem.domains.items()}
        if any(len(values) == 0 for values in domains.values()):
            return None
        return self._backtrack({}, domains)

    def _is_consistent(self, variable, value, assignment):
        """True when 'variable = value' breaks no constraint with assigned variables."""
        for other, check, _ in self.problem.neighbours[variable]:
            if other in assignment:
                self.stats["constraint_checks"] += 1
                if not check(value, assignment[other]):
                    return False
        return True

    def _legal_values(self, variable, assignment, domains):
        """Values of a variable that are still possible given the current assignment."""
        return [value for value in domains[variable]
                if self._is_consistent(variable, value, assignment)]

    def _unassigned_degree(self, variable, assignment):
        """Number of unassigned variables this variable shares a constraint with."""
        return len(set(other for other, _, _ in self.problem.neighbours[variable]
                       if other not in assignment))

    def _select_variable(self, assignment, domains):
        """
        Choose the next variable to assign.
        MRV: fewest legal values first. DH: break ties by the highest degree.
        Without heuristics the variables are taken in their listed order.
        """
        unassigned = [variable for variable in self.problem.variables
                      if variable not in assignment]
        if not self.use_mrv and not self.use_degree:
            return unassigned[0]

        def ranking(variable):
            """Sort key: (remaining values, -degree, original position)."""
            remaining = len(self._legal_values(variable, assignment, domains)) \
                if self.use_mrv else 0
            degree = self._unassigned_degree(variable, assignment) if self.use_degree else 0
            return (remaining, -degree, self.problem.variables.index(variable))

        return min(unassigned, key=ranking)

    def _order_values(self, variable, assignment, domains):
        """
        Choose the order in which the values of a variable are tried.
        LCV: the value that removes the fewest options from the neighbours first.
        """
        values = list(domains[variable])
        if not self.use_lcv:
            return values

        def blocked_options(value):
            """Count neighbour values that 'variable = value' would rule out."""
            count = 0
            for other, check, _ in self.problem.neighbours[variable]:
                if other in assignment:
                    continue
                for other_value in domains[other]:
                    if not check(value, other_value):
                        count += 1
            return count

        return sorted(values, key=lambda value: (blocked_options(value), values.index(value)))

    def _forward_check(self, variable, value, assignment, domains):
        """
        FORWARD CHECKING: after 'variable = value', delete from every
        unassigned neighbour the values that are no longer possible.
        Returns the reduced domains, or None if a neighbour has no value left.
        """
        reduced = {name: list(values) for name, values in domains.items()}
        reduced[variable] = [value]
        for other, check, _ in self.problem.neighbours[variable]:
            if other in assignment:
                continue
            kept = []
            for other_value in reduced[other]:
                self.stats["constraint_checks"] += 1
                if check(value, other_value):
                    kept.append(other_value)
            self.stats["pruned_values"] += len(reduced[other]) - len(kept)
            reduced[other] = kept
            if not kept:
                return None
        return reduced

    def _backtrack(self, assignment, domains):
        """
        BACKTRACKING: assign one variable at a time; when a choice leads to a
        dead end, undo it (backtrack) and try the next value.
        """
        if len(assignment) == len(self.problem.variables):
            return dict(assignment)
        variable = self._select_variable(assignment, domains)
        if variable not in self.order:
            self.order.append(variable)
        for value in self._order_values(variable, assignment, domains):
            if not self._is_consistent(variable, value, assignment):
                continue
            self.stats["assignments"] += 1
            assignment[variable] = value
            next_domains = domains
            if self.use_forward_checking:
                next_domains = self._forward_check(variable, value, assignment, domains)
            if next_domains is not None:
                solution = self._backtrack(assignment, next_domains)
                if solution is not None:
                    return solution
            del assignment[variable]
            self.stats["backtracks"] += 1
        return None


# ---------------------------------------------------------------------------
# THE CAMPUS SCHEDULING PROBLEM
# ---------------------------------------------------------------------------

def _different(value_a, value_b):
    """Constraint '!=': the two sessions must have different values."""
    return value_a != value_b


def _before(value_a, value_b):
    """Constraint '<': the first session must come before the second."""
    return value_a < value_b


def build_slot_problem(fixed_slots=None, restricted=None):
    """
    Stage 1 problem: choose a time slot for every group.

    fixed_slots : {group: slot} for groups whose booking is already confirmed
    restricted  : {group: [slots]} to limit the choices of some groups
                  (used for a preferred slot or a priority policy)
    """
    all_slots = sorted(data.CSP_TIME_SLOTS)
    domains = {group: list(all_slots) for group in data.CSP_GROUPS}
    for group, slot in (fixed_slots or {}).items():
        domains[group] = [slot]
    for group, slots in (restricted or {}).items():
        domains[group] = [slot for slot in domains[group] if slot in slots]

    constraints = []
    for group_a, group_b, label in data.CSP_DIFFERENT_SLOT:
        constraints.append((group_a, group_b, _different,
                            "{} != {} ({})".format(group_a, group_b, label)))
    for group_a, group_b, label in data.CSP_PRECEDENCE:
        constraints.append((group_a, group_b, _before,
                            "{} < {} ({})".format(group_a, group_b, label)))
    return ConstraintProblem(data.CSP_GROUPS, domains, constraints)


def build_room_problem(slot_assignment, fixed_rooms=None):
    """
    Stage 2 problem: choose a room for every group.
    Two groups that received the SAME time slot must be in different rooms.
    """
    domains = {group: list(data.CSP_ROOMS) for group in data.CSP_GROUPS}
    for group, room in (fixed_rooms or {}).items():
        domains[group] = [room]
    constraints = []
    groups = list(data.CSP_GROUPS)
    for index, group_a in enumerate(groups):
        for group_b in groups[index + 1:]:
            if slot_assignment[group_a] == slot_assignment[group_b]:
                constraints.append((group_a, group_b, _different,
                                    "{} and {} share slot {}, rooms must differ".format(
                                        group_a, group_b, slot_assignment[group_a])))
    return ConstraintProblem(groups, domains, constraints)


def slot_preference_order(priority, preferred_slot):
    """
    Decide which slots to try for the requesting group, in order.
    A value of None in the list means "any slot, let the solver choose".

        Urgent : earliest slot first (the preferred slot is overridden)
        High   : preferred slot, then earliest slot first
        Normal : preferred slot, then any slot          (also when no ANN ran)
        Low    : preferred slot, then latest slot first (keeps early slots free)
    Returns (list of attempts, sentence describing the policy).
    """
    earliest_first = sorted(data.CSP_TIME_SLOTS)
    latest_first = sorted(data.CSP_TIME_SLOTS, reverse=True)

    def with_preference(order):
        """Put the preferred slot in front of an ordered list of slots."""
        if preferred_slot is None:
            return list(order)
        return [preferred_slot] + [slot for slot in order if slot != preferred_slot]

    if priority == "Urgent":
        return earliest_first, "Urgent priority: the earliest feasible slot is given."
    if priority == "High":
        return with_preference(earliest_first), \
            "High priority: preferred slot if feasible, otherwise the earliest feasible slot."
    if priority == "Low":
        return with_preference(latest_first), \
            "Low priority: preferred slot if feasible, otherwise the latest feasible slot."
    attempts = ([preferred_slot] if preferred_slot is not None else []) + [None]
    return attempts, "Normal handling: preferred slot if feasible, otherwise any feasible slot."


def explain_blocked_slot(group_id, slot, fixed_slots):
    """
    Give the most specific reason why a group cannot take a slot:
    a clash with a confirmed booking, the precedence rule, or (when the cause
    is indirect) the general statement that no conflict-free timetable exists.
    """
    all_slots = sorted(data.CSP_TIME_SLOTS)
    for group_a, group_b, label in data.CSP_DIFFERENT_SLOT:
        if group_id in (group_a, group_b):
            other = group_b if group_id == group_a else group_a
            if fixed_slots.get(other) == slot:
                return "{} already holds that slot and {} != {} ({})".format(
                    other, group_a, group_b, label)
    for first, second, _ in data.CSP_PRECEDENCE:
        if group_id == second:
            if slot == all_slots[0]:
                return "{} must be scheduled before {}, so {} cannot take the first slot".format(
                    first, second, second)
            if first in fixed_slots and fixed_slots[first] >= slot:
                return "{} is booked in slot {} and must come before {}".format(
                    first, fixed_slots[first], second)
        if group_id == first:
            if slot == all_slots[-1]:
                return "{} must be scheduled before {}, so {} cannot take the last slot".format(
                    first, second, first)
            if second in fixed_slots and fixed_slots[second] <= slot:
                return "{} is booked in slot {} and must come after {}".format(
                    second, fixed_slots[second], first)
    return "no conflict-free timetable exists with that choice"


# Bookings confirmed during this run of the program: {group: (slot, room)}.
_confirmed_bookings = {}


def get_confirmed_bookings():
    """Return a copy of the bookings confirmed so far in this session."""
    return dict(_confirmed_bookings)


def reset_bookings():
    """Forget every confirmed booking (start with an empty timetable)."""
    _confirmed_bookings.clear()


def verify_timetable(timetable):
    """
    Independently re-check a finished timetable {group: (slot, room)} against
    every constraint. Returns the list of broken constraints (empty = valid).
    """
    slots = {group: value[0] for group, value in timetable.items()}
    rooms = {group: value[1] for group, value in timetable.items()}
    broken = build_slot_problem().violations(slots)
    broken += build_room_problem(slots).violations(rooms)
    return broken


def schedule_session(group_id, priority=None, preferred_slot=None):
    """
    Operational entry point used by the Request Router.

    Finds a conflict-free slot and room for the session of 'group_id',
    respecting all constraints and every booking already confirmed.
    Returns a dictionary describing the assignment, the full timetable that
    proves it is conflict-free, the policy applied and the solver statistics.
    """
    if group_id not in data.CSP_GROUPS:
        raise SchedulingError("'{}' is not a known group.".format(group_id))
    if preferred_slot is not None and preferred_slot not in data.CSP_TIME_SLOTS:
        raise SchedulingError("Slot {} does not exist.".format(preferred_slot))

    result = {
        "success": False,
        "group": group_id,
        "already_booked": False,
        "attempt_notes": [],
        "policy": "",
        "stats": {},
        "variable_order": [],
        "timetable": {},
    }

    # A group that already holds a confirmed booking keeps it.
    if group_id in _confirmed_bookings:
        slot, room = _confirmed_bookings[group_id]
        result.update(success=True, already_booked=True, slot=slot, room=room,
                      slot_label=data.CSP_TIME_SLOTS[slot],
                      policy="This group already has a confirmed booking; it was kept.",
                      timetable={group: {"slot": value[0], "room": value[1],
                                         "confirmed": True}
                                 for group, value in _confirmed_bookings.items()})
        return result

    fixed_slots = {group: value[0] for group, value in _confirmed_bookings.items()}
    fixed_rooms = {group: value[1] for group, value in _confirmed_bookings.items()}
    attempts, policy = slot_preference_order(priority, preferred_slot)
    result["policy"] = policy

    # ---- Stage 1: time slots -------------------------------------------
    slot_solution = None
    for wanted_slot in attempts:
        restricted = {group_id: [wanted_slot]} if wanted_slot is not None else None
        solver = BacktrackingSolver(build_slot_problem(fixed_slots, restricted))
        slot_solution = solver.solve()
        if slot_solution is not None:
            result["stats"] = dict(solver.stats)
            result["variable_order"] = list(solver.order)
            break
        result["attempt_notes"].append("Slot {} ({}) is not possible for {}: {}.".format(
            wanted_slot, data.CSP_TIME_SLOTS[wanted_slot], group_id,
            explain_blocked_slot(group_id, wanted_slot, fixed_slots)))

    if slot_solution is None:
        result["policy"] += " No conflict-free time slot could be found."
        return result

    # ---- Stage 2: rooms -------------------------------------------------
    room_solver = BacktrackingSolver(build_room_problem(slot_solution, fixed_rooms))
    room_solution = room_solver.solve()
    if room_solution is None:
        result["attempt_notes"].append("Not enough rooms for the sessions that share a slot.")
        return result

    # ---- Confirm only the requesting group's booking --------------------
    slot = slot_solution[group_id]
    room = room_solution[group_id]
    _confirmed_bookings[group_id] = (slot, room)
    result.update(success=True, slot=slot, room=room, slot_label=data.CSP_TIME_SLOTS[slot])
    result["timetable"] = {
        group: {"slot": slot_solution[group], "room": room_solution[group],
                "confirmed": group in _confirmed_bookings}
        for group in data.CSP_GROUPS
    }
    result["violations"] = verify_timetable(
        {group: (slot_solution[group], room_solution[group]) for group in data.CSP_GROUPS})
    return result


def compare_strategies():
    """
    Solve the Stage 1 problem with different heuristic combinations and
    return their statistics, used by the CSP demonstration.
    """
    strategies = [
        ("Plain backtracking", dict(use_mrv=False, use_degree=False, use_lcv=False,
                                    use_forward_checking=False)),
        ("Backtracking + Forward Checking", dict(use_mrv=False, use_degree=False,
                                                 use_lcv=False, use_forward_checking=True)),
        ("MRV + Degree", dict(use_mrv=True, use_degree=True, use_lcv=False,
                              use_forward_checking=False)),
        ("MRV + Degree + LCV + Forward Checking", dict(use_mrv=True, use_degree=True,
                                                       use_lcv=True,
                                                       use_forward_checking=True)),
    ]
    rows = []
    for name, options in strategies:
        solver = BacktrackingSolver(build_slot_problem(), **options)
        solution = solver.solve()
        rows.append({"strategy": name, "solution": solution, "stats": dict(solver.stats),
                     "order": list(solver.order)})
    return rows
