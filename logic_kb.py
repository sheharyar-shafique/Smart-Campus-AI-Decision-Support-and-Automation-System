"""
logic_kb.py
===========
MODULE 4 - LOGIC / KNOWLEDGE BASE

The rule-based reasoning engine and GATEKEEPER of the system. It answers
questions such as:
    - Is this user eligible for the AI course?        Eligible(Ali, AI)
    - May this user use the lab?                      UsesLab(DrKhan, Lab1)
    - Is this user authorised to book a session?      CanBook(Ali, Lab1)
    - Is the role the user claims really true?        Student(Sara)

How it reasons:
    The knowledge base holds FACTS and RULES written in first-order logic
    (definite clauses). A query is ALLOWED only if it is ENTAILED by the
    knowledge base.
        - Forward chaining  (data driven)  derives every fact that follows
          from the rules and records WHICH rule produced it (the proof).
        - Backward chaining (goal driven)  proves the same query a second,
          independent way; the two answers are compared as a self-check.
    When a query is not entailed, the engine explains exactly which facts
    are missing, so a rejected user is told why.

If the request is not allowed, the Request Router stops the pipeline here:
the CSP scheduler never runs before logical validation.
"""

from dataclasses import dataclass
from typing import Tuple

import campus_data as data

# Safety limit for backward chaining (protects against circular rule sets).
MAX_PROOF_DEPTH = 25


class KnowledgeBaseError(Exception):
    """Raised when a fact or rule given to the knowledge base is malformed."""


@dataclass(frozen=True)
class Rule:
    """One definite clause: premise1 AND premise2 AND ... => conclusion."""

    name: str
    premises: Tuple[tuple, ...]
    conclusion: tuple
    meaning: str = ""


# ---------------------------------------------------------------------------
# SMALL HELPERS FOR TERMS AND ATOMS
# ---------------------------------------------------------------------------

def is_variable(term):
    """A term is a variable when it starts with a small letter (x, c, x_3)."""
    return isinstance(term, str) and term[:1].islower()


def is_ground(atom):
    """An atom is ground when none of its arguments is a variable."""
    return not any(is_variable(argument) for argument in atom[1:])


def format_atom(atom):
    """Write an atom the way it appears in logic: Predicate(arg1, arg2)."""
    if len(atom) == 1:
        return atom[0]
    return "{}({})".format(atom[0], ", ".join(atom[1:]))


def format_rule(rule):
    """Write a rule the way it appears in the diagram: A & B => C."""
    premises = " & ".join(format_atom(premise) for premise in rule.premises)
    return "{}: {} => {}".format(rule.name, premises, format_atom(rule.conclusion))


def parse_atom(text):
    """
    Read an atom typed as text, for example 'Eligible(Sara, AI)', and return
    it as a tuple ('Eligible', 'Sara', 'AI').
    Raises KnowledgeBaseError when the text is not written in that form.
    """
    cleaned = str(text).strip()
    opening = cleaned.find("(")
    if opening <= 0 or not cleaned.endswith(")"):
        raise KnowledgeBaseError(
            "Write the query as Predicate(argument, argument), e.g. Eligible(Sara, AI).")
    predicate = cleaned[:opening].strip()
    arguments = [part.strip() for part in cleaned[opening + 1:-1].split(",")]
    names = [predicate] + arguments
    if not all(name.replace("_", "").isalnum() for name in names):
        raise KnowledgeBaseError("Names may contain only letters, digits and underscores.")
    if not predicate[0].isupper():
        raise KnowledgeBaseError("A predicate name must start with a capital letter.")
    return tuple(names)


def resolve(term, bindings):
    """Follow variable bindings until a constant or an unbound variable is reached."""
    while is_variable(term) and term in bindings:
        term = bindings[term]
    return term


def substitute(atom, bindings):
    """Replace every bound variable of an atom by its value."""
    return (atom[0],) + tuple(resolve(argument, bindings) for argument in atom[1:])


def unify(atom_a, atom_b, bindings):
    """
    Try to make two atoms identical by binding variables.
    Returns the extended bindings, or None when the atoms cannot match.
    (No function symbols exist in this KB, so no occurs-check is needed.)
    """
    if atom_a[0] != atom_b[0] or len(atom_a) != len(atom_b):
        return None
    new_bindings = dict(bindings)
    for term_a, term_b in zip(atom_a[1:], atom_b[1:]):
        term_a = resolve(term_a, new_bindings)
        term_b = resolve(term_b, new_bindings)
        if term_a == term_b:
            continue
        if is_variable(term_a):
            new_bindings[term_a] = term_b
        elif is_variable(term_b):
            new_bindings[term_b] = term_a
        else:
            return None
    return new_bindings


# ---------------------------------------------------------------------------
# THE KNOWLEDGE BASE
# ---------------------------------------------------------------------------

class KnowledgeBase:
    """Facts + rules with forward chaining, backward chaining and explanations."""

    def __init__(self, facts, rules):
        """
        Load the given facts and rules, checking that each one is well formed,
        then run forward chaining once so queries can be answered immediately.
        """
        self.base_facts = []
        self.rules = []
        self.derived = {}        # derived fact -> (rule name, premises used)
        self.trace = []          # readable log of every inference step
        self._all_facts = []     # base + derived, in the order they became known
        self._rename_counter = 0
        for rule in rules:
            self.add_rule(rule)
        for fact in facts:
            self.add_fact(fact, rerun=False)
        self.forward_chain()

    def add_rule(self, rule):
        """
        Add one rule (a Rule object or a dictionary from campus_data).
        Every variable of the conclusion must appear in a premise, otherwise
        the rule could conclude something that is not fully known.
        """
        if isinstance(rule, dict):
            rule = Rule(rule["name"], tuple(tuple(p) for p in rule["premises"]),
                        tuple(rule["conclusion"]), rule.get("meaning", ""))
        if not rule.premises:
            raise KnowledgeBaseError("Rule {} has no premises.".format(rule.name))
        premise_variables = set()
        for premise in rule.premises:
            premise_variables.update(term for term in premise[1:] if is_variable(term))
        for term in rule.conclusion[1:]:
            if is_variable(term) and term not in premise_variables:
                raise KnowledgeBaseError(
                    "Rule {}: variable '{}' of the conclusion is not bound by any premise."
                    .format(rule.name, term))
        self.rules.append(rule)

    def add_fact(self, fact, rerun=True):
        """
        Add one ground fact, for example ('Completed', 'Sara', 'ProgrammingFundamentals').
        Forward chaining is run again so new consequences are derived at once.
        Returns True if the fact was new.
        """
        fact = tuple(fact)
        if len(fact) < 1 or not all(isinstance(part, str) and part for part in fact):
            raise KnowledgeBaseError("A fact must be a tuple of non-empty names.")
        if not is_ground(fact):
            raise KnowledgeBaseError("Fact {} must not contain variables.".format(
                format_atom(fact)))
        if fact in self.base_facts:
            return False
        self.base_facts.append(fact)
        if rerun:
            self.forward_chain()
        return True

    # ----------------------------------------------------- forward chaining

    def _match_premises(self, premises, bindings, known_facts):
        """
        Find every way to satisfy a list of premises with the known facts.
        Yields one variable-binding dictionary per successful match.
        """
        if not premises:
            yield bindings
            return
        first, rest = premises[0], premises[1:]
        pattern = substitute(first, bindings)
        for fact in known_facts:
            extended = unify(pattern, fact, bindings)
            if extended is not None:
                for result in self._match_premises(rest, extended, known_facts):
                    yield result

    def forward_chain(self):
        """
        FORWARD CHAINING: repeatedly fire every rule whose premises are all
        known and add its conclusion, until nothing new can be added.
        Records the rule and premises behind every derived fact.
        """
        self.derived = {}
        self.trace = []
        self._all_facts = list(self.base_facts)
        known = set(self._all_facts)
        round_number = 0
        changed = True
        while changed:
            changed = False
            round_number += 1
            for rule in self.rules:
                matches = list(self._match_premises(rule.premises, {}, list(self._all_facts)))
                for bindings in matches:
                    conclusion = substitute(rule.conclusion, bindings)
                    if conclusion in known:
                        continue
                    used = tuple(substitute(premise, bindings) for premise in rule.premises)
                    known.add(conclusion)
                    self._all_facts.append(conclusion)
                    self.derived[conclusion] = (rule.name, used)
                    self.trace.append("Round {}: {} fired on {} -> {}".format(
                        round_number, rule.name,
                        " & ".join(format_atom(premise) for premise in used),
                        format_atom(conclusion)))
                    changed = True
        return list(self._all_facts)

    def all_facts(self):
        """Return every known fact (given facts first, then derived facts)."""
        return list(self._all_facts)

    def ask(self, query):
        """
        Return every known fact that matches the query. The query may contain
        variables: ('Instructor', 'DrKhan', 'c') asks "instructor of anything?".
        An empty list means the query is NOT entailed.
        """
        query = tuple(query)
        return [fact for fact in self._all_facts if unify(query, fact, {}) is not None]

    def entails(self, query):
        """True when the query follows from the knowledge base (forward chaining)."""
        return len(self.ask(query)) > 0

    # ---------------------------------------------------- backward chaining

    def _fresh_rule(self, rule):
        """
        Give the variables of a rule fresh names (x -> x_7) so that two uses
        of the same rule inside one proof never share a variable by accident.
        """
        self._rename_counter += 1
        suffix = "_{}".format(self._rename_counter)

        def rename(atom):
            """Rename the variables of one atom."""
            return (atom[0],) + tuple(term + suffix if is_variable(term) else term
                                      for term in atom[1:])

        return [rename(premise) for premise in rule.premises], rename(rule.conclusion)

    def _prove_goal(self, goal, bindings, depth):
        """
        BACKWARD CHAINING (OR step): a goal is proved either by a given fact
        or by any rule whose conclusion matches it and whose premises can all
        be proved in turn. Yields one binding dictionary per proof found.
        """
        goal = substitute(goal, bindings)
        for fact in self.base_facts:
            extended = unify(goal, fact, bindings)
            if extended is not None:
                yield extended
        if depth >= MAX_PROOF_DEPTH:
            return
        for rule in self.rules:
            premises, conclusion = self._fresh_rule(rule)
            extended = unify(goal, conclusion, bindings)
            if extended is not None:
                for result in self._prove_all(premises, extended, depth + 1):
                    yield result

    def _prove_all(self, goals, bindings, depth):
        """BACKWARD CHAINING (AND step): prove every goal of a list, left to right."""
        if not goals:
            yield bindings
            return
        for extended in self._prove_goal(goals[0], bindings, depth):
            for result in self._prove_all(goals[1:], extended, depth):
                yield result

    def prove_backward(self, query):
        """True when the query can be proved goal-first (backward chaining)."""
        for _ in self._prove_goal(tuple(query), {}, 0):
            return True
        return False

    # --------------------------------------------------------- explanations

    def build_proof(self, fact):
        """
        Return the numbered proof of a known fact: every line is either a
        given fact or the result of a rule applied to earlier lines.
        """
        steps = []
        numbers = {}

        def visit(current):
            """Add the proof lines of 'current' (premises first) and return its line number."""
            if current in numbers:
                return numbers[current]
            if current in self.derived:
                rule_name, premises = self.derived[current]
                used = [str(visit(premise)) for premise in premises]
                reason = "rule {} applied to step {}".format(rule_name, ", ".join(used))
            else:
                reason = "given fact"
            steps.append((current, reason))
            numbers[current] = len(steps)
            return len(steps)

        visit(tuple(fact))
        return ["{}. {}   [{}]".format(number, format_atom(atom), reason)
                for number, (atom, reason) in enumerate(steps, 1)]

    def _rules_concluding(self, query):
        """Return (rule, bindings) for every rule whose conclusion matches the query."""
        matches = []
        for rule in self.rules:
            bindings = unify(rule.conclusion, query, {})
            if bindings is not None:
                matches.append((rule, bindings))
        return matches

    def explain_failure(self, query, depth=0):
        """
        Explain WHY a query is not entailed: for every rule that could
        conclude it, list which premises are satisfied and which are missing
        (and, recursively, why the missing ones cannot be derived).
        """
        query = tuple(query)
        indent = "   " * depth
        candidates = self._rules_concluding(query)
        if not candidates:
            return ["{}- {} is not a known fact and no rule can conclude it.".format(
                indent, format_atom(query))]
        lines = []
        for rule, bindings in candidates:
            lines.append("{}- Rule {} could prove {}, it needs:".format(
                indent, rule.name, format_atom(query)))
            for premise in rule.premises:
                needed = substitute(premise, bindings)
                if self.entails(needed):
                    lines.append("{}     [satisfied] {}".format(indent, format_atom(needed)))
                else:
                    lines.append("{}     [MISSING]   {}".format(indent, format_atom(needed)))
                    if depth < 4 and is_ground(needed) and self._rules_concluding(needed):
                        lines.extend(self.explain_failure(needed, depth + 2))
        return lines

    def missing_fact_options(self, query, depth=0):
        """
        Return the alternative sets of GIVEN facts that would make the query
        true. Each alternative is a list of facts that must all be added.
        Example for UsesLab(Sara, Lab1):
            [[Enrolled(Sara, AI)], [Teaches(Sara, AI)]]
        """
        query = tuple(query)
        if self.entails(query):
            return [[]]
        candidates = self._rules_concluding(query)
        if not candidates or depth > 6:
            return [[query]]
        options = []
        for rule, bindings in candidates:
            partial_options = [[]]
            for premise in rule.premises:
                needed = substitute(premise, bindings)
                premise_options = self.missing_fact_options(needed, depth + 1)
                partial_options = [done + extra for done in partial_options
                                   for extra in premise_options]
            for option in partial_options:
                if option not in options:
                    options.append(option)
        return options


# ---------------------------------------------------------------------------
# THE CAMPUS KNOWLEDGE BASE AND THE REQUEST CHECK
# ---------------------------------------------------------------------------

_campus_kb = None


def get_knowledge_base():
    """Return the single shared campus knowledge base (created on first use)."""
    global _campus_kb
    if _campus_kb is None:
        _campus_kb = KnowledgeBase(data.KB_FACTS, data.KB_RULES)
    return _campus_kb


def reset_knowledge_base():
    """Discard facts added at run time and reload the predefined knowledge base."""
    global _campus_kb
    _campus_kb = None
    return get_knowledge_base()


def build_role_claim(user_name, role):
    """
    Translate the role typed in the form into the logical claim to verify.
    'Instructor' uses a variable: instructor of SOME course c.
    """
    if role == "Student":
        return ("Student", user_name)
    if role == "Instructor":
        return ("Instructor", user_name, "c")
    if role == "Staff":
        return ("Staff", user_name)
    raise KnowledgeBaseError("Unknown role '{}'.".format(role))


def build_request_query(request):
    """
    Translate a request into the logical query that decides it.

        Eligibility_Check / Course_Eligibility -> Eligible(user, course)
        Eligibility_Check / Lab_Access         -> UsesLab(user, lab)
        Eligibility_Check / Booking_Permission -> CanBook(user, lab)
        Booking, Urgent and Full requests      -> CanBook(user, Lab1)
    """
    if request.request_type == "Eligibility_Check":
        predicate = {
            "Course_Eligibility": "Eligible",
            "Lab_Access": "UsesLab",
            "Booking_Permission": "CanBook",
        }[request.check_type]
        return (predicate, request.user_name, request.target)
    return ("CanBook", request.user_name, data.BOOKING_RESOURCE)


def _describe_missing(options, outcome="It would be allowed"):
    """Turn the alternatives from missing_fact_options into one readable sentence."""
    parts = [" and ".join(format_atom(fact) for fact in option) for option in options if option]
    if not parts:
        return ""
    return "{} if the knowledge base contained: {}.".format(outcome, "  OR  ".join(parts))


def evaluate_request(request, priority=None):
    """
    Operational entry point used by the Request Router (the GATEKEEPER).

    Step 1  verify the role the user claims         (authorisation of role)
    Step 2  check whether the request query is entailed (eligibility / access)
    Step 3  build the proof, or the explanation of the rejection

    'priority' is the level predicted by the ANN. It is only recorded: a high
    priority can never turn a rejection into an approval.
    Returns a dictionary; its 'allowed' entry decides whether the pipeline
    continues to the CSP scheduler.
    """
    kb = get_knowledge_base()
    role_claim = build_role_claim(request.user_name, request.role)
    role_matches = kb.ask(role_claim)
    query = build_request_query(request)

    result = {
        "role_claim": format_atom(role_claim),
        "role_supported": bool(role_matches),
        "query": format_atom(query),
        "allowed": False,
        "proof": [],
        "analysis": [],
        "reason": "",
        "hint": "",
        "priority_seen": priority,
        "methods_agree": True,
        "stopped_at": "",
    }

    # Step 1 - the claimed role must itself be entailed by the knowledge base.
    if not role_matches:
        result["stopped_at"] = "role"
        result["analysis"] = kb.explain_failure(role_claim)
        result["reason"] = ("The role '{}' claimed by {} could not be verified: {} is not "
                            "entailed by the knowledge base.").format(
            request.role, request.user_name, format_atom(role_claim))
        result["hint"] = _describe_missing(kb.missing_fact_options(role_claim),
                                           "The role would be verified")
        return result
    result["role_proof"] = kb.build_proof(role_matches[0])

    # Step 2 - entailment of the actual question, checked by both methods.
    entailed_forward = kb.entails(query)
    entailed_backward = kb.prove_backward(query)
    result["methods_agree"] = (entailed_forward == entailed_backward)
    result["allowed"] = entailed_forward and entailed_backward

    # Step 3 - proof or explanation.
    if result["allowed"]:
        result["proof"] = kb.build_proof(query)
        result["reason"] = "{} is entailed by the knowledge base.".format(format_atom(query))
    else:
        result["analysis"] = kb.explain_failure(query)
        result["reason"] = "{} is NOT entailed by the knowledge base.".format(format_atom(query))
        result["hint"] = _describe_missing(kb.missing_fact_options(query))
    return result
