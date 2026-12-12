"""
campus_system.py
================
THE REQUEST LIFECYCLE (end-to-end story of one request)

    1. User submits a structured request.
    2. Input & Preprocessing validates and standardises it.
    3. Request Router selects the pipeline.
    4. The relevant AI modules execute.
    5. The Final Response is generated and shown to the user.

handle_request() below is the single doorway into the system. The menu, the
demo scenarios and the automated tests all go through it, so every request
is treated exactly the same way.
"""

from final_response import build_final_response, build_invalid_response
from preprocessing import ValidationError, preprocess_request
from request_router import execute_request


def handle_request(raw_request):
    """
    Take one raw structured form through the whole lifecycle.

    Returns a dictionary with:
        accepted      - False when preprocessing refused the form
        status        - INVALID, COMPLETED, REJECTED or FAILED
        request       - the clean request object (None if refused)
        execution     - every module's output (None if refused)
        response_text - the final response to show to the user
    A bad form never crashes the system: it produces an INVALID response
    listing the problems.
    """
    try:
        request = preprocess_request(raw_request)
    except ValidationError as error:
        return {
            "accepted": False,
            "status": "INVALID",
            "request": None,
            "execution": None,
            "response_text": build_invalid_response(raw_request, error.problems),
        }

    execution = execute_request(request)
    return {
        "accepted": True,
        "status": execution["status"],
        "request": request,
        "execution": execution,
        "response_text": build_final_response(execution),
    }
