"""
request_router.py
=================
MODULE 2 - REQUEST ROUTER

The control-flow brain of the platform. It reads the request type and
decides WHICH modules run and IN WHAT ORDER. The router never solves a
request itself; it only directs it to the correct modules.

Pipelines (the request type decides the pipeline):

    Navigation_Only         Search
    Eligibility_Check       Logic/KB
    Booking_or_Scheduling   Logic/KB -> CSP            (-> Search if a route is wanted)
    Urgent_Service_Request  ANN -> Logic/KB -> CSP     (-> Search if a route is wanted)
    Full_Service_Request    ANN -> Logic/KB -> CSP -> Search

Rules enforced here:
    - Logic/KB is the gatekeeper: if it does not allow the request, the
      pipeline STOPS and the remaining modules are skipped.
    - CSP therefore never runs before logical validation.
    - The ANN result is only passed along as a priority level; it is never
      used to approve or reject anything.
"""

import ann_priority
import csp_scheduler
import logic_kb
import search_navigation

# Readable names of the modules, used in traces and in the final response.
MODULE_LABELS = {
    "ANN": "ANN Priority",
    "LOGIC": "Logic / KB",
    "CSP": "CSP Scheduler",
    "SEARCH": "Search & Navigation",
}

# The routing table: request type -> ordered list of modules.
PIPELINE_TABLE = {
    "Navigation_Only": ("SEARCH",),
    "Eligibility_Check": ("LOGIC",),
    "Booking_or_Scheduling": ("LOGIC", "CSP"),
    "Urgent_Service_Request": ("ANN", "LOGIC", "CSP"),
    "Full_Service_Request": ("ANN", "LOGIC", "CSP", "SEARCH"),
}

# Why each pipeline looks the way it does (shown to the user).
PIPELINE_REASONS = {
    "Navigation_Only": "A route question needs only the Search module; no priority, "
                       "permission or scheduling is involved.",
    "Eligibility_Check": "A rule question is answered by the Logic / KB module alone; "
                         "no route or schedule is needed.",
    "Booking_or_Scheduling": "A booking must first be authorised by Logic / KB and is then "
                             "scheduled by the CSP module.",
    "Urgent_Service_Request": "An urgent request is first rated by the ANN, then authorised "
                              "by Logic / KB and scheduled by the CSP module.",
    "Full_Service_Request": "A full-service request uses every module: ANN priority, "
                            "Logic / KB authorisation, CSP scheduling and Search routing.",
}


class RoutingError(Exception):
    """Raised when the router receives a request it has no pipeline for."""


def select_pipeline(request):
    """
    Choose the module pipeline for a request.
    Starts from the routing table and adds the Search module at the end when
    the user asked for route guidance to the assigned room.
    Returns (list of module names, reason for the choice).
    """
    if request.request_type not in PIPELINE_TABLE:
        raise RoutingError("No pipeline is defined for request type '{}'.".format(
            request.request_type))
    pipeline = list(PIPELINE_TABLE[request.request_type])
    reason = PIPELINE_REASONS[request.request_type]
    if request.need_route and "SEARCH" not in pipeline:
        pipeline.append("SEARCH")
        reason += " Route guidance was requested, so Search is added after the assignment."
    return pipeline, reason


def _run_ann(request, execution):
    """Run the ANN module: predict the priority level from the feature vector."""
    execution["ann"] = ann_priority.predict_priority(request.feature_vector)
    execution["trace"].append("ANN Priority -> priority level '{}'".format(
        execution["ann"]["priority"]))
    return True


def _run_logic(request, execution):
    """
    Run the Logic / KB module (the gatekeeper).
    Returns False - which stops the pipeline - when the request is not allowed.
    An Eligibility_Check always ends here: its answer (yes or no) IS the result.
    """
    priority = execution["ann"]["priority"] if execution["ann"] else None
    execution["logic"] = logic_kb.evaluate_request(request, priority)
    allowed = execution["logic"]["allowed"]
    execution["trace"].append("Logic / KB -> {} : {}".format(
        execution["logic"]["query"], "ALLOWED" if allowed else "NOT ALLOWED"))
    if allowed or request.request_type == "Eligibility_Check":
        return True
    execution["status"] = "REJECTED"
    execution["stop_reason"] = execution["logic"]["reason"]
    return False


def _run_csp(request, execution):
    """
    Run the CSP module: assign a slot and a room to the requested group.
    The ANN priority (if any) only chooses which feasible slot is preferred.
    Returns False when no conflict-free assignment exists.
    """
    priority = execution["ann"]["priority"] if execution["ann"] else None
    execution["csp"] = csp_scheduler.schedule_session(request.group_id, priority,
                                                      request.preferred_slot)
    if execution["csp"]["success"]:
        execution["trace"].append("CSP Scheduler -> {} in slot {} at {}".format(
            request.group_id, execution["csp"]["slot"], execution["csp"]["room"]))
        return True
    execution["trace"].append("CSP Scheduler -> no conflict-free assignment")
    execution["status"] = "FAILED"
    execution["stop_reason"] = "The scheduler could not find a conflict-free slot and room."
    return False


def _run_search(request, execution):
    """
    Run the Search module.
    Navigation_Only uses the destination typed by the user; the other request
    types are guided to the room that the CSP module has just assigned.
    """
    if request.request_type == "Navigation_Only":
        destination = request.destination
        route_mode = request.route_mode
    else:
        destination = execution["csp"]["room"]
        route_mode = "Shortest_Distance"
    execution["search"] = search_navigation.find_route(request.source, destination, route_mode)
    result = execution["search"]["result"]
    execution["trace"].append("Search & Navigation -> {} route with {} stop(s)".format(
        execution["search"]["algorithm"], result.stops))
    if not result.found:
        execution["status"] = "FAILED"
        execution["stop_reason"] = "No route exists between {} and {}.".format(
            request.source, destination)
        return False
    return True


# Which function runs which module.
MODULE_RUNNERS = {
    "ANN": _run_ann,
    "LOGIC": _run_logic,
    "CSP": _run_csp,
    "SEARCH": _run_search,
}


def execute_request(request):
    """
    Route a clean request through its pipeline and collect every module's
    output in one 'execution' dictionary for the Final Response layer.

    A module that reports "stop" (Logic rejection, CSP failure) ends the
    pipeline; the modules after it are recorded as skipped. Any unexpected
    error inside a module is caught, so one module can never crash the system.
    """
    pipeline, reason = select_pipeline(request)
    execution = {
        "request": request,
        "pipeline": pipeline,
        "pipeline_reason": reason,
        "executed": [],
        "skipped": [],
        "status": "COMPLETED",
        "stop_reason": "",
        "trace": ["Request Router -> pipeline: " + " -> ".join(
            MODULE_LABELS[name] for name in pipeline)],
        "ann": None,
        "logic": None,
        "csp": None,
        "search": None,
    }

    for position, module_name in enumerate(pipeline):
        try:
            keep_going = MODULE_RUNNERS[module_name](request, execution)
        except Exception as error:  # safety net: report the failure instead of crashing
            execution["status"] = "FAILED"
            execution["stop_reason"] = "{} could not finish: {}".format(
                MODULE_LABELS[module_name], error)
            keep_going = False
        execution["executed"].append(module_name)
        if not keep_going:
            execution["skipped"] = list(pipeline[position + 1:])
            break
    return execution
