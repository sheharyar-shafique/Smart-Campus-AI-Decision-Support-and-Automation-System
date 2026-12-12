"""
module_demos.py
===============
Demonstrations that open up each AI module and show HOW it works inside:

    Search  - the algorithm policy and a side-by-side comparison of all
              search algorithms on one route
    Logic   - facts, rules, the forward-chaining trace, proofs, a rejected
              query with its explanation, and a "what if" experiment
    CSP     - the scheduling problem and the effect of each heuristic
    ANN     - training report of the Perceptron and the MLP, sample predictions

These demonstrations do not change how requests are handled; they only make
the modules' behaviour visible (useful for the report and the viva).
"""

import textwrap

import ann_priority
import campus_data as data
import csp_scheduler
import logic_kb
import search_navigation
from preprocessing import encode_features

WIDTH = 78


def show_wrapped(show, text, indent=""):
    """Show a long line wrapped to the screen width; continuation lines use 'indent'."""
    for line in textwrap.wrap(text, width=WIDTH, subsequent_indent=indent) or [""]:
        show(line)


def print_heading(title, show=print):
    """Print a section heading."""
    show("")
    show("=" * WIDTH)
    show(" " + title)
    show("=" * WIDTH)


# ---------------------------------------------------------------------------
# SEARCH
# ---------------------------------------------------------------------------

def show_search_demo(source="Main_Gate", destination="AI_Lab", show=print):
    """
    Show the search policy decisions for a route and compare every search
    algorithm on it (path, stops, cost and number of places expanded).
    """
    print_heading("SEARCH & NAVIGATION DEMO   {} -> {}".format(source, destination), show)

    show(" 1) POLICY: which algorithm does the system choose?")
    algorithm, reason = search_navigation.select_algorithm("Fewest_Stops", destination)
    show("    Fewest_Stops (unweighted)                  -> {}".format(algorithm))
    algorithm, reason = search_navigation.select_algorithm("Shortest_Distance", destination,
                                                           heuristic_scale=1.0)
    show("    Shortest_Distance, raw straight-line h     -> {}".format(algorithm))
    consistent, violation = search_navigation.heuristic_is_consistent(destination, 1.0)
    if consistent:
        show("        (the raw heuristic happens to be consistent for this destination)")
    else:
        show_wrapped(show, "        raw h is NOT consistent: " + violation, "        ")
    algorithm, reason = search_navigation.select_algorithm("Shortest_Distance", destination)
    show("    Shortest_Distance, scaled h (x {:.3f})      -> {}".format(
        search_navigation.HEURISTIC_SCALE, algorithm))
    algorithm, reason = search_navigation.select_algorithm("Shortest_Distance", destination,
                                                           use_heuristic=False)
    show("    Shortest_Distance, no heuristic            -> {}".format(algorithm))

    show("")
    show(" 2) COMPARISON OF ALL ALGORITHMS ON THIS ROUTE")
    show("    {:<20} {:>5} {:>5} {:>9}".format("Algorithm", "Stops", "Cost", "Expanded"))
    show("    " + "-" * 42)
    results = search_navigation.compare_algorithms(source, destination)
    for result in results:
        if result.found:
            show("    {:<20} {:>5} {:>5} {:>9}".format(
                result.algorithm, result.stops, result.cost, result.nodes_expanded))
            show_wrapped(show, "        path: " + " > ".join(result.path), "              ")
        else:
            show("    {:<20} {:>5} {:>5} {:>9}".format(
                result.algorithm, "-", "-", result.nodes_expanded))
            show("        " + result.note)

    by_name = {result.algorithm: result for result in results}
    best_cost = by_name["UCS"].cost
    fewest_stops = by_name["BFS"].stops
    show("")
    show(" 3) WHAT THE TABLE SHOWS")
    show("    Optimal walking cost = {} (UCS, A*, RBFS).  Fewest stops = {} (BFS, IDS,"
         .format(best_cost, fewest_stops))
    show("    Bidirectional).  A* expanded {} places against {} for UCS: the heuristic"
         .format(by_name["A*"].nodes_expanded, by_name["UCS"].nodes_expanded))
    show("    saves work without losing optimality.  DFS and Greedy are fast but their")
    show("    routes are not guaranteed to be the best.")
    return results


# ---------------------------------------------------------------------------
# LOGIC
# ---------------------------------------------------------------------------

def show_logic_demo(show=print):
    """
    Show the knowledge base, the forward-chaining trace, one proof, one
    rejected query with its explanation, and a what-if experiment in which a
    fact is added and the rejected query becomes entailed.
    """
    print_heading("LOGIC / KNOWLEDGE BASE DEMO", show)
    kb = logic_kb.reset_knowledge_base()

    show(" 1) GIVEN FACTS")
    for fact in kb.base_facts:
        show("    " + logic_kb.format_atom(fact))
    show("")
    show(" 2) RULES (first-order definite clauses)")
    for rule in kb.rules:
        show("    " + logic_kb.format_rule(rule))
        show_wrapped(show, "        " + rule.meaning, "        ")

    show("")
    show(" 3) FORWARD CHAINING TRACE (facts derived by firing rules)")
    for step in kb.trace:
        show_wrapped(show, "    " + step, "        ")

    show("")
    show(" 4) ENTAILMENT QUERIES (forward chaining | backward chaining)")
    queries = [("Eligible", "Ali", "AI"), ("Eligible", "Sara", "AI"),
               ("UsesLab", "Ali", "Lab1"), ("UsesLab", "DrKhan", "Lab1"),
               ("UsesLab", "Sara", "Lab1"), ("CanBook", "MrAhmed", "Lab1")]
    for query in queries:
        show("    {:<28} {:<12} | {}".format(
            logic_kb.format_atom(query),
            "entailed" if kb.entails(query) else "not entailed",
            "proved" if kb.prove_backward(query) else "not proved"))

    show("")
    show(" 5) PROOF OF  CanBook(DrKhan, Lab1)")
    for step in kb.build_proof(("CanBook", "DrKhan", "Lab1")):
        show("    " + step)

    show("")
    show(" 6) WHY  Eligible(Sara, AI)  IS REJECTED")
    for step in kb.explain_failure(("Eligible", "Sara", "AI")):
        show("    " + step)

    show("")
    show(" 7) WHAT IF Sara completes Programming Fundamentals?")
    kb.add_fact(("Completed", "Sara", "ProgrammingFundamentals"))
    show("    Fact added: Completed(Sara, ProgrammingFundamentals)")
    show("    Eligible(Sara, AI) is now: {}".format(
        "ENTAILED" if kb.entails(("Eligible", "Sara", "AI")) else "not entailed"))
    for step in kb.build_proof(("Eligible", "Sara", "AI")):
        show("    " + step)
    logic_kb.reset_knowledge_base()
    show("    (The knowledge base was reset to its original facts afterwards.)")


def run_custom_query(text, show=print):
    """
    Answer a query typed by the user, for example 'UsesLab(Ali, Lab1)'.
    Shows the proof when it is entailed, otherwise the explanation.
    """
    kb = logic_kb.get_knowledge_base()
    try:
        query = logic_kb.parse_atom(text)
    except logic_kb.KnowledgeBaseError as error:
        show("    " + str(error))
        return False
    if kb.entails(query):
        show("    {} is ENTAILED.".format(logic_kb.format_atom(query)))
        if logic_kb.is_ground(query):
            for step in kb.build_proof(query):
                show("    " + step)
        else:
            for fact in kb.ask(query):
                show("    matches " + logic_kb.format_atom(fact))
        return True
    show("    {} is NOT entailed.".format(logic_kb.format_atom(query)))
    for step in kb.explain_failure(query):
        show("    " + step)
    return False


# ---------------------------------------------------------------------------
# CSP
# ---------------------------------------------------------------------------

def show_csp_demo(show=print):
    """
    Show the scheduling problem and solve it with four solver settings to
    make the effect of MRV, Degree, LCV and Forward Checking visible.
    """
    print_heading("CSP SCHEDULER DEMO", show)
    show(" 1) THE PROBLEM")
    show("    Variables : " + ", ".join(data.CSP_GROUPS))
    show("    Domain    : " + ", ".join("Slot {} ({})".format(slot, label)
                                        for slot, label in sorted(data.CSP_TIME_SLOTS.items())))
    show("    Rooms     : " + ", ".join(data.CSP_ROOMS) + "   (assigned in stage 2)")
    show("    Constraints:")
    for group_a, group_b, label in data.CSP_DIFFERENT_SLOT:
        show("       {} != {}   ({})".format(group_a, group_b, label))
    for group_a, group_b, label in data.CSP_PRECEDENCE:
        show("       {} <  {}   ({})".format(group_a, group_b, label))

    show("")
    show(" 2) EFFECT OF THE HEURISTICS (stage 1: time slots)")
    show("    {:<40} {:>7} {:>10} {:>7}".format("Strategy", "Assign", "Backtrack", "Pruned"))
    show("    " + "-" * 68)
    rows = csp_scheduler.compare_strategies()
    for row in rows:
        stats = row["stats"]
        show("    {:<40} {:>7} {:>10} {:>7}".format(
            row["strategy"], stats["assignments"], stats["backtracks"], stats["pruned_values"]))
    show("")
    for row in rows:
        show("    {:<40} order: {}".format(row["strategy"], " ".join(row["order"])))

    best = rows[-1]
    show("")
    show(" 3) SOLUTION FOUND BY THE FULL SOLVER")
    rooms = csp_scheduler.BacktrackingSolver(
        csp_scheduler.build_room_problem(best["solution"])).solve()
    for group in data.CSP_GROUPS:
        slot = best["solution"][group]
        show("    {}  Slot {} ({})  {}".format(group, slot, data.CSP_TIME_SLOTS[slot],
                                               rooms[group]))
    broken = csp_scheduler.verify_timetable(
        {group: (best["solution"][group], rooms[group]) for group in data.CSP_GROUPS})
    show("    Constraint check: {}".format("all satisfied" if not broken else broken))
    show("")
    show("    MRV + Degree start with G3 (it has the most constraints), and Forward")
    show("    Checking removes impossible values early, so no backtracking is needed.")
    return rows


# ---------------------------------------------------------------------------
# ANN
# ---------------------------------------------------------------------------

def _training_progress(show):
    """Build a progress callback that reports the loss every 25 epochs."""
    def report(epoch, loss):
        """Print one progress line during training."""
        if epoch == 1 or epoch % 25 == 0:
            show("    epoch {:>3}  average loss {:.4f}".format(epoch, loss))
    return report


def show_ann_demo(show=print, retrain=False):
    """
    Show the training report of both networks and their predictions on a few
    hand-picked requests. With retrain=True the networks are trained again
    from scratch and the loss is printed while training runs.
    """
    print_heading("ANN PRIORITY DEMO", show)
    show_wrapped(show, " Inputs x1..x7 : " + ", ".join(data.FEATURE_NAMES), "                 ")
    show(" Perceptron    : 7 inputs -> 1 output (step activation), Urgent yes/no")
    show(" MLP           : {} (tanh hidden layers, softmax output)".format(
        " -> ".join(str(size) for size in ann_priority.MLP_LAYER_SIZES)))
    show("")
    if retrain:
        show(" 1) TRAINING BOTH NETWORKS FROM SCRATCH")
        predictor = ann_priority.retrain(_training_progress(show))
    else:
        predictor = ann_priority.get_predictor(_training_progress(show))
        show(" 1) MODELS READY ({})".format(
            "loaded from trained_model.json" if predictor.loaded_from_cache
            else "trained now and saved to trained_model.json"))

    show("")
    show(" 2) TRAINING REPORT")
    for line in predictor.report_lines():
        show("    " + line)

    show("")
    show(" 3) SAMPLE PREDICTIONS")
    show("    {:<11} {:<23} {:>3} {:>4} {:>5} {:>4} {:>4}   {:<7} {}".format(
        "Role", "Request type", "Sev", "Time", "Crowd", "Dist", "Elig", "MLP", "Perceptron"))
    show("    " + "-" * 74)
    samples = [
        ("Student", "Urgent_Service_Request", 5, 5, 4, 6.0, 1),
        ("Instructor", "Full_Service_Request", 4, 4, 3, 5.0, 1),
        ("Student", "Full_Service_Request", 3, 3, 3, 5.0, 1),
        ("Staff", "Urgent_Service_Request", 2, 3, 2, 3.0, 1),
        ("Student", "Full_Service_Request", 1, 1, 1, 1.0, 0),
    ]
    for sample in samples:
        prediction = predictor.predict(encode_features(*sample))
        show("    {:<11} {:<23} {:>3} {:>4} {:>5} {:>4} {:>4}   {:<7} {}".format(
            sample[0], sample[1], sample[2], sample[3], sample[4], sample[5], sample[6],
            prediction["priority"],
            "Urgent" if prediction["perceptron_urgent"] else "Not urgent"))
    show("")
    show("    The ANN only predicts priority. It never approves or rejects a request.")
    return predictor


# ---------------------------------------------------------------------------
# OVERVIEW OF THE PREDEFINED CAMPUS DATA
# ---------------------------------------------------------------------------

def show_campus_overview(show=print):
    """Show the campus map, the knowledge base and the current timetable."""
    print_heading("CAMPUS MAP", show)
    for place in data.CAMPUS_COORDINATES:
        links = ", ".join("{} ({})".format(neighbour, cost) for neighbour, cost
                          in sorted(search_navigation.GRAPH[place].items()))
        show_wrapped(show, " {:<17}{:<8} -> {}".format(
            place, str(data.CAMPUS_COORDINATES[place]), links), " " * 30)

    print_heading("KNOWLEDGE BASE", show)
    kb = logic_kb.get_knowledge_base()
    show_wrapped(show, " Facts : " + ", ".join(logic_kb.format_atom(fact)
                                               for fact in kb.base_facts), "         ")
    for rule in kb.rules:
        show(" " + logic_kb.format_rule(rule))

    print_heading("TIMETABLE (bookings confirmed in this session)", show)
    bookings = csp_scheduler.get_confirmed_bookings()
    if not bookings:
        show(" No booking has been confirmed yet.")
    for group in sorted(bookings):
        slot, room = bookings[group]
        show(" {}  Slot {} ({})  {}".format(group, slot, data.CSP_TIME_SLOTS[slot], room))


def run_all_module_demos(show=print):
    """Run the four module demonstrations one after another."""
    show_search_demo(show=show)
    show_logic_demo(show=show)
    show_csp_demo(show=show)
    show_ann_demo(show=show)
