"""
final_response.py
=================
MODULE 7 - FINAL RESPONSE LAYER

The output aggregation layer. It collects the results of the modules that
actually ran and presents them as ONE coherent answer:

    - priority summary            (only if the ANN ran)
    - eligibility / authorisation (only if Logic / KB ran)
    - assignment                  (only if the CSP ran)
    - route                       (only if Search ran)
    - explanation in plain words  (always)

It does no reasoning of its own; it only communicates what the modules found,
including the reason when a request was rejected.
"""

import textwrap

import campus_data as data
from request_router import MODULE_LABELS

# Width of the printed response (plain ASCII so it prints on any console).
WIDTH = 78


def _line(character="-"):
    """A horizontal separator line."""
    return character * WIDTH


def _wrap(text, indent="   "):
    """Wrap a long sentence so it fits the response width, keeping the indent."""
    return textwrap.fill(str(text), width=WIDTH, initial_indent=indent,
                         subsequent_indent=indent)


def _format_path(path):
    """Write a route as  A -> B -> C."""
    return " -> ".join(path)


def _pipeline_text(execution):
    """The full path of the request through the system, as one string."""
    stages = ["Input & Preprocessing", "Request Router"]
    stages += [MODULE_LABELS[name] for name in execution["executed"]]
    stages.append("Final Response")
    return " -> ".join(stages)


def _preprocessing_section(request):
    """Lines describing the standard request object built by preprocessing."""
    lines = [" [1] INPUT & PREPROCESSING  (clean, standard request object)"]
    fields = ", ".join("{} = {}".format(name, value) for name, value in request.filled_fields())
    lines.append(_wrap("Fields: " + (fields if fields else "(none)")))
    if request.feature_vector is not None:
        pairs = ", ".join("{} {}".format(name, value)
                          for name, value in zip(data.FEATURE_NAMES, request.feature_vector))
        lines.append(_wrap("ANN feature vector x1..x7: " + pairs))
    for note in request.notes:
        lines.append(_wrap("Note: " + note))
    return lines


def _router_section(execution):
    """Lines describing the pipeline chosen by the Request Router."""
    lines = [" [2] REQUEST ROUTER  (which modules run, and why)"]
    lines.append(_wrap("Planned pipeline: " + " -> ".join(
        MODULE_LABELS[name] for name in execution["pipeline"])))
    lines.append(_wrap("Why: " + execution["pipeline_reason"]))
    if execution["skipped"]:
        lines.append(_wrap("Skipped after the stop: " + ", ".join(
            MODULE_LABELS[name] for name in execution["skipped"])))
    return lines


def _ann_section(ann):
    """Lines of the priority summary produced by the ANN module."""
    lines = [" [ANN] PRIORITY"]
    lines.append("   Predicted priority (MLP) : {}  (confidence {:.1%})".format(
        ann["priority"], ann["confidence"]))
    lines.append("   Class probabilities      : " + "  ".join(
        "{} {:.1%}".format(level, ann["probabilities"][level])
        for level in data.PRIORITY_LEVELS))
    lines.append("   Perceptron baseline      : {}".format(
        "Urgent" if ann["perceptron_urgent"] else "Not urgent"))
    lines.append(_wrap("Priority only orders the request. It does not approve it; "
                       "permission is decided by Logic / KB."))
    return lines


def _logic_section(logic, request):
    """Lines of the eligibility / authorisation result produced by Logic / KB."""
    lines = [" [LOGIC / KB] ELIGIBILITY AND AUTHORISATION"]
    lines.append("   Role check : {}  ->  {}".format(
        logic["role_claim"], "verified" if logic["role_supported"] else "NOT verified"))
    lines.append("   Query      : {}".format(logic["query"]))
    if logic["stopped_at"] == "role":
        answer = "NOT EVALUATED - the claimed role is not verified  ->  NOT ALLOWED"
    elif logic["allowed"]:
        answer = "ENTAILED  ->  ALLOWED"
    elif request.request_type == "Eligibility_Check":
        answer = "NOT ENTAILED  ->  NOT ALLOWED"
    else:
        answer = "NOT ENTAILED  ->  REQUEST REJECTED"
    lines.append("   Result     : {}".format(answer))
    if logic["proof"]:
        lines.append("   Proof (forward chaining, confirmed by backward chaining):")
        for step in logic["proof"]:
            lines.append("      " + step)
    if logic["analysis"]:
        lines.append("   Why it could not be proved:")
        for step in logic["analysis"]:
            lines.append("      " + step)
    if logic["hint"]:
        lines.append(_wrap(logic["hint"]))
    return lines


def _csp_section(csp):
    """Lines of the slot / room assignment produced by the CSP module."""
    lines = [" [CSP] ASSIGNMENT"]
    if not csp["success"]:
        lines.append("   No conflict-free assignment could be found.")
        for note in csp["attempt_notes"]:
            lines.append(_wrap(note))
        return lines
    lines.append("   Session of {} : Slot {} ({})  in  {}".format(
        csp["group"], csp["slot"], csp["slot_label"], csp["room"]))
    lines.append(_wrap("Policy: " + csp["policy"]))
    for note in csp["attempt_notes"]:
        lines.append(_wrap("Tried: " + note))
    if csp["timetable"]:
        lines.append("   Conflict-free timetable behind this decision:")
        for group in sorted(csp["timetable"]):
            entry = csp["timetable"][group]
            lines.append("      {}  Slot {} ({})  {:<13} {}".format(
                group, entry["slot"], data.CSP_TIME_SLOTS[entry["slot"]], entry["room"],
                "confirmed booking" if entry["confirmed"] else "tentative"))
    if csp.get("stats"):
        stats = csp["stats"]
        lines.append(_wrap(
            "Solver (MRV + Degree + LCV + Forward Checking): {} assignments, {} backtracks, "
            "{} values pruned. Variable order: {}.".format(
                stats["assignments"], stats["backtracks"], stats["pruned_values"],
                ", ".join(csp["variable_order"]))))
    if csp.get("violations") == []:
        lines.append("   All constraints re-checked: none violated.")
    return lines


def _search_section(search):
    """Lines of the route produced by the Search module."""
    result = search["result"]
    lines = [" [SEARCH] ROUTE"]
    lines.append("   From {} to {}  ({} graph)".format(
        search["source"], search["destination"], search["graph_type"]))
    lines.append(_wrap("Algorithm: {} - {}.".format(search["algorithm"], search["reason"])))
    if not result.found:
        lines.append("   No route was found.")
    elif result.stops == 0:
        lines.append("   You are already at {}.".format(search["destination"]))
    else:
        lines.append(_wrap("Path: " + _format_path(result.path)))
        lines.append("   Stops: {}    Walking cost: {}    Places expanded: {}".format(
            result.stops, result.cost, result.nodes_expanded))
    return lines


def _summary_sentences(execution):
    """Build the plain-language explanation shown at the end of every response."""
    request = execution["request"]
    ann, logic, csp, search = (execution["ann"], execution["logic"], execution["csp"],
                               execution["search"])
    sentences = []

    if ann:
        sentences.append("Your request was rated {} priority.".format(ann["priority"]))

    if logic:
        if request.request_type == "Eligibility_Check":
            sentences.append("Answer to your question {}: {}. {}".format(
                logic["query"], "YES" if logic["allowed"] else "NO", logic["reason"]))
            if logic["hint"]:
                sentences.append(logic["hint"])
        elif logic["allowed"]:
            sentences.append("You are authorised: {}".format(logic["reason"]))
        else:
            sentences.append("Your request was REJECTED at the rule check. {}".format(
                logic["reason"]))
            if logic["hint"]:
                sentences.append(logic["hint"])
            sentences.append("Because permission was not granted, no slot or room was "
                             "assigned and no route was computed.")

    if csp and csp["success"]:
        if csp["already_booked"]:
            sentences.append("{} already holds a booking: Slot {} ({}) in {}.".format(
                csp["group"], csp["slot"], csp["slot_label"], csp["room"]))
        else:
            sentences.append("{} is booked for Slot {} ({}) in {}.".format(
                csp["group"], csp["slot"], csp["slot_label"], csp["room"]))
            if request.preferred_slot and request.preferred_slot != csp["slot"]:
                sentences.append("Your preferred slot {} could not be given without "
                                 "breaking a constraint.".format(request.preferred_slot))
    elif csp:
        sentences.append("No conflict-free slot and room could be found for {}.".format(
            csp["group"]))

    if search:
        result = search["result"]
        if result.found and result.stops == 0:
            sentences.append("You are already at {}.".format(search["destination"]))
        elif result.found and search["graph_type"] == "unweighted":
            sentences.append("Route with the fewest stops ({}): {}.".format(
                result.stops, _format_path(result.path)))
        elif result.found:
            sentences.append("Shortest route (cost {}): {}.".format(
                result.cost, _format_path(result.path)))
        else:
            sentences.append("No route could be found.")

    if execution["status"] == "FAILED" and execution["stop_reason"]:
        sentences.append("The request could not be completed: {}".format(
            execution["stop_reason"]))
    return sentences


def build_final_response(execution):
    """
    Combine everything into the single final response text.
    Only the sections of modules that actually ran are included.
    """
    request = execution["request"]
    lines = [_line("=")]
    title = " SMART CAMPUS AI - FINAL RESPONSE"
    lines.append(title + request.request_id.rjust(WIDTH - len(title) - 1))
    lines.append(_line("="))
    lines.append(" User         : {} ({})".format(request.user_name, request.role))
    lines.append(" Request type : {}".format(request.request_type))
    lines.append(" Status       : {}".format(execution["status"]))
    lines.append(textwrap.fill("Path taken   : " + _pipeline_text(execution), width=WIDTH,
                               initial_indent=" ", subsequent_indent="                "))
    lines.append(_line())
    lines.extend(_preprocessing_section(request))
    lines.extend(_router_section(execution))
    lines.append(_line())

    if execution["ann"]:
        lines.extend(_ann_section(execution["ann"]))
    if execution["logic"]:
        lines.extend(_logic_section(execution["logic"], request))
    if execution["csp"]:
        lines.extend(_csp_section(execution["csp"]))
    if execution["search"]:
        lines.extend(_search_section(execution["search"]))

    lines.append(_line())
    lines.append(" FINAL ANSWER")
    for sentence in _summary_sentences(execution):
        lines.append(textwrap.fill(sentence, width=WIDTH, initial_indent=" - ",
                                   subsequent_indent="   "))
    lines.append(_line("="))
    return "\n".join(lines)


def build_invalid_response(raw_request, problems):
    """
    Build the response for a form that preprocessing refused.
    Lists every problem so the user can correct the form in one go.
    """
    lines = [_line("=")]
    lines.append(" SMART CAMPUS AI - REQUEST NOT ACCEPTED")
    lines.append(_line("="))
    lines.append(" Status       : INVALID INPUT (stopped at Input & Preprocessing)")
    lines.append(" Path taken   : Input & Preprocessing -> Final Response")
    lines.append(_line())
    shown = raw_request if isinstance(raw_request, dict) else {"form": raw_request}
    typed = ", ".join("{} = '{}'".format(name, value) for name, value in shown.items()
                      if str(value).strip() != "")
    lines.append(_wrap("What was typed: " + (typed if typed else "(empty form)")))
    lines.append(" Problems found:")
    for number, problem in enumerate(problems, 1):
        lines.append(textwrap.fill("{}. {}".format(number, problem), width=WIDTH,
                                   initial_indent="   ", subsequent_indent="      "))
    lines.append(_line())
    lines.append(_wrap("No AI module was run. Please correct the form and submit it again.",
                       indent=" "))
    lines.append(_line("="))
    return "\n".join(lines)
