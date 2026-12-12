"""
demo_scenarios.py
=================
Prepared example requests that show every pipeline of the system, including
a rejection by the rule check and forms refused by preprocessing.

Each scenario is a raw structured form, exactly as a user would type it
(note the deliberately untidy spelling in some of them: preprocessing must
clean it). 'expect' is the status the system should end with; the automated
tests use it to confirm the system behaves as designed.
"""

import csp_scheduler
from campus_system import handle_request

SCENARIOS = (
    {
        "title": "Navigation_Only - weighted route (policy picks A*)",
        "expect": "COMPLETED",
        "form": {"user_name": "ali", "role": "student", "request_type": "Navigation_Only",
                 "source": "main gate", "destination": "ai lab",
                 "route_mode": "Shortest_Distance"},
    },
    {
        "title": "Navigation_Only - unweighted route (policy picks BFS)",
        "expect": "COMPLETED",
        "form": {"user_name": "Sara", "role": "Student", "request_type": "navigation",
                 "source": "Hostel", "destination": "Exam_Hall", "route_mode": "fewest stops"},
    },
    {
        "title": "Eligibility_Check - Ali is eligible for the AI course (rule R1)",
        "expect": "COMPLETED",
        "form": {"user_name": "Ali", "role": "Student", "request_type": "Eligibility_Check",
                 "check_type": "Course_Eligibility", "target": "AI"},
    },
    {
        "title": "Eligibility_Check - Sara is NOT eligible (a fact is missing)",
        "expect": "COMPLETED",
        "form": {"user_name": "Sara", "role": "Student", "request_type": "Eligibility_Check",
                 "check_type": "Course_Eligibility", "target": "AI"},
    },
    {
        "title": "Eligibility_Check - Dr Khan may use Lab1 (chain R2 then R4)",
        "expect": "COMPLETED",
        "form": {"user_name": "Dr. Khan", "role": "Instructor",
                 "request_type": "Eligibility_Check", "check_type": "Lab_Access"},
    },
    {
        "title": "Booking_or_Scheduling - Ali books G3, preferred slot breaks a constraint",
        "expect": "COMPLETED",
        "form": {"user_name": "Ali", "role": "Student",
                 "request_type": "Booking_or_Scheduling", "group_id": "G3",
                 "preferred_slot": "1"},
    },
    {
        "title": "Booking_or_Scheduling - Sara is REJECTED by Logic/KB (CSP never runs)",
        "expect": "REJECTED",
        "form": {"user_name": "Sara", "role": "Student",
                 "request_type": "Booking_or_Scheduling", "group_id": "G2"},
    },
    {
        "title": "Urgent_Service_Request - Dr Khan, high severity (ANN -> Logic -> CSP)",
        "expect": "COMPLETED",
        "form": {"user_name": "DrKhan", "role": "Instructor",
                 "request_type": "Urgent_Service_Request", "group_id": "G4",
                 "severity": "5", "time_sensitivity": "5", "crowd_level": "4",
                 "distance": "6", "eligibility_flag": "yes"},
    },
    {
        "title": "Full_Service_Request - Ali (ANN -> Logic -> CSP -> Search)",
        "expect": "COMPLETED",
        "form": {"user_name": "Ali", "role": "Student",
                 "request_type": "Full_Service_Request", "group_id": "G1",
                 "source": "Main_Gate", "severity": "4", "time_sensitivity": "3",
                 "crowd_level": "3", "distance": "5", "eligibility_flag": "yes"},
    },
    {
        "title": "Full_Service_Request - staff member, low severity (Low priority)",
        "expect": "COMPLETED",
        "form": {"user_name": "Mr Ahmed", "role": "Staff",
                 "request_type": "Full_Service_Request", "group_id": "G6",
                 "source": "hostel", "severity": "1", "time_sensitivity": "2",
                 "crowd_level": "1", "distance": "2", "eligibility_flag": "yes"},
    },
    {
        "title": "Full_Service_Request - URGENT priority but NOT authorised (ANN cannot approve)",
        "expect": "REJECTED",
        "form": {"user_name": "Sara", "role": "Student",
                 "request_type": "Full_Service_Request", "group_id": "G5",
                 "source": "Library", "severity": "5", "time_sensitivity": "5",
                 "crowd_level": "5", "distance": "9", "eligibility_flag": "yes"},
    },
    {
        "title": "Role check - Sara claims to be an Instructor (role not verified)",
        "expect": "REJECTED",
        "form": {"user_name": "Sara", "role": "Instructor",
                 "request_type": "Booking_or_Scheduling", "group_id": "G2"},
    },
    {
        "title": "Request type left empty - preprocessing detects it from the fields",
        "expect": "COMPLETED",
        "form": {"user_name": "Ali", "role": "Student", "source": "Cafeteria",
                 "destination": "Seminar_Room"},
    },
    {
        "title": "Invalid form - wrong role, unknown place, rating out of range",
        "expect": "INVALID",
        "form": {"user_name": "Bilal99", "role": "Visitor",
                 "request_type": "Full_Service_Request", "group_id": "G9",
                 "source": "Swimming Pool", "severity": "9", "time_sensitivity": "abc",
                 "crowd_level": "3", "distance": "-4", "eligibility_flag": "maybe"},
    },
    {
        "title": "Invalid form - required fields missing",
        "expect": "INVALID",
        "form": {"user_name": "Ali", "role": "Student", "request_type": "Navigation_Only",
                 "source": "Library"},
    },
)


def run_scenario(number):
    """
    Run one prepared scenario (numbered from 1) through the full system.
    Returns (scenario, outcome from handle_request).
    """
    if number < 1 or number > len(SCENARIOS):
        raise IndexError("Scenario number must be from 1 to {}.".format(len(SCENARIOS)))
    scenario = SCENARIOS[number - 1]
    return scenario, handle_request(dict(scenario["form"]))


def run_all_scenarios(show=print):
    """
    Run every prepared scenario in order on a fresh timetable and print each
    final response. Returns the list of (title, expected status, real status).
    """
    csp_scheduler.reset_bookings()
    summary = []
    for number in range(1, len(SCENARIOS) + 1):
        scenario, outcome = run_scenario(number)
        show("")
        show("#" * 78)
        show("# SCENARIO {}: {}".format(number, scenario["title"]))
        show("#" * 78)
        show(outcome["response_text"])
        summary.append((scenario["title"], scenario["expect"], outcome["status"]))
    show("")
    show("SCENARIO SUMMARY")
    for number, (title, expected, actual) in enumerate(summary, 1):
        mark = "as expected" if expected == actual else "UNEXPECTED (wanted {})".format(expected)
        show(" {:>2}. {:<9} {}  - {}".format(number, actual, mark, title))
    return summary
