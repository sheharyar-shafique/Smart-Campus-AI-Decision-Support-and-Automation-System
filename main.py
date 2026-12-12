"""
main.py
=======
SMART CAMPUS AI DECISION SUPPORT AND AUTOMATION SYSTEM
Entry point and menu of the program.

How to run:
    python main.py              interactive menu
    python main.py --demo       run every prepared scenario and exit
    python main.py --modules    run the four module demonstrations and exit
    python main.py --map        open the visual campus map directly

The menu only collects what the user types. All checking of the typed values
is done by the Input & Preprocessing module, and all decisions are made by
the AI modules behind the Request Router.
"""

import sys
import textwrap

import ann_priority
import campus_data as data
import csp_scheduler
import demo_scenarios
import logic_kb
import module_demos
from campus_system import handle_request
from preprocessing import match_option

try:
    import campus_map_view
except ImportError:   # a few minimal Python installs come without tkinter
    campus_map_view = None

WIDTH = 78

# Remembered while the program runs: the last route the system computed,
# so the visual map can show it.
_session = {"last_route": None}


class FormCancelled(Exception):
    """Raised when the user types 'cancel' (or closes the input) inside a form."""


def read_line(prompt_text):
    """
    Read one line typed by the user.
    Typing 'cancel', pressing Ctrl+C or closing the input raises
    FormCancelled so the program returns to the menu instead of crashing.
    """
    try:
        answer = input(prompt_text)
    except (EOFError, KeyboardInterrupt):
        print("")
        raise FormCancelled()
    if answer.strip().lower() == "cancel":
        raise FormCancelled()
    return answer.strip()


def pause():
    """Wait for the user to press Enter before returning to a menu."""
    try:
        input("\nPress Enter to continue...")
    except (EOFError, KeyboardInterrupt):
        print("")


def print_wrapped(text, indent="   "):
    """Print a long line wrapped to the screen width (continuation lines indented)."""
    print(textwrap.fill(text, width=WIDTH, subsequent_indent=indent))


def open_visual_map(route=None):
    """
    Open the visual campus map window (optionally showing a route) and wait
    until the user closes it. Explains the situation instead of crashing
    when this computer cannot show windows.
    """
    if campus_map_view is None:
        print("The visual map needs tkinter, which this Python installation does not have.")
        return
    print("The map window is open. Close it to come back to this menu.")
    campus_map_view.open_map_window(route)


def after_response(outcome):
    """
    Called after a final response was printed. When the request produced a
    route, remember it and offer to show it on the visual map; otherwise
    just wait for Enter.
    """
    execution = outcome.get("execution")
    route = execution["search"] if execution and execution.get("search") else None
    if route is None or not route["result"].found:
        pause()
        return
    _session["last_route"] = route
    try:
        answer = read_line("\nShow this route on the visual map? (yes/no, Enter = no): ")
    except FormCancelled:
        return
    if answer.lower() in ("yes", "y"):
        open_visual_map(route)


def print_options(title, options):
    """Print a numbered list of options under a title."""
    print(title)
    for number, option in enumerate(options, 1):
        print("   {}) {}".format(number, option))


def choose_request_type():
    """
    Ask which of the five request types the user wants, repeating the
    question until a valid number or name is typed.
    """
    print_options("Request type:", data.REQUEST_TYPES)
    while True:
        answer = read_line("Choose 1-{}: ".format(len(data.REQUEST_TYPES)))
        try:
            return match_option(answer, data.REQUEST_TYPES, "request_type")
        except ValueError as error:
            print_wrapped("   " + str(error))


def ask_ratings(form):
    """Ask the five values that feed the ANN and store them in the form."""
    form["severity"] = read_line("Severity, 1 (minor) to 5 (critical): ")
    form["time_sensitivity"] = read_line("Time sensitivity, 1 (can wait) to 5 (immediate): ")
    form["crowd_level"] = read_line("Crowd level on campus, 1 (empty) to 5 (very crowded): ")
    form["distance"] = read_line("Distance from the service point, 0 to 10 map units: ")
    form["eligibility_flag"] = read_line("Are you registered for this service? (yes/no): ")


def fill_request_form():
    """
    Show the structured request form and return the raw answers as a
    dictionary. Only the questions of the chosen request type are asked.
    Nothing is validated here: that is the job of preprocessing.
    """
    print("")
    print("-" * WIDTH)
    print(" NEW REQUEST   (type 'cancel' at any question to go back to the menu)")
    print("-" * WIDTH)
    form = {}
    form["user_name"] = read_line("Your name (known users: {}): ".format(
        ", ".join(data.KNOWN_USERS)))
    print_options("Role:", data.ROLES)
    form["role"] = read_line("Choose role (number or name): ")
    form["request_type"] = choose_request_type()
    places = ", ".join(data.CAMPUS_COORDINATES)

    if form["request_type"] == "Navigation_Only":
        print_wrapped("Places: " + places)
        form["source"] = read_line("Where are you now? ")
        form["destination"] = read_line("Where do you want to go? ")
        print_options("Route mode:", data.ROUTE_MODES)
        form["route_mode"] = read_line("Choose route mode (Enter = Shortest_Distance): ")

    elif form["request_type"] == "Eligibility_Check":
        print_options("What do you want to check?", data.CHECK_TYPES)
        form["check_type"] = read_line("Choose check (number or name): ")
        form["target"] = read_line("Course or lab (Enter = default, e.g. AI or Lab1): ")

    else:
        form["group_id"] = read_line("Project group to schedule ({}): ".format(
            ", ".join(data.CSP_GROUPS)))
        form["preferred_slot"] = read_line("Preferred slot {} (Enter = no preference): ".format(
            ", ".join("{}={}".format(slot, label)
                      for slot, label in sorted(data.CSP_TIME_SLOTS.items()))))
        if form["request_type"] in ("Urgent_Service_Request", "Full_Service_Request"):
            ask_ratings(form)
        if form["request_type"] == "Full_Service_Request":
            print_wrapped("Places: " + places)
            form["source"] = read_line("Where are you now? (route starts here): ")
        else:
            form["need_route"] = read_line("Do you want a route to the assigned room? (yes/no): ")
            if form["need_route"].lower() in ("yes", "y", "1", "true"):
                print_wrapped("Places: " + places)
                form["source"] = read_line("Where are you now? ")
    return form


def submit_request_flow():
    """Menu action 1: fill the form, run the request, show the final response."""
    try:
        form = fill_request_form()
    except FormCancelled:
        print("Request cancelled.")
        return
    outcome = handle_request(form)
    print("")
    print(outcome["response_text"])
    after_response(outcome)


def scenario_menu():
    """Menu action 2: run one prepared scenario, or all of them."""
    while True:
        print("")
        print("-" * WIDTH)
        print(" PREPARED DEMO SCENARIOS")
        print("-" * WIDTH)
        for number, scenario in enumerate(demo_scenarios.SCENARIOS, 1):
            print(" {:>2}) {}".format(number, scenario["title"]))
        print("  A) Run ALL scenarios (starts with an empty timetable)")
        print("  0) Back")
        try:
            answer = read_line("Choose: ").lower()
        except FormCancelled:
            return
        if answer == "0":
            return
        if answer == "a":
            demo_scenarios.run_all_scenarios()
            pause()
            continue
        try:
            scenario, outcome = demo_scenarios.run_scenario(int(answer))
        except (ValueError, IndexError):
            print("Please type a scenario number, A or 0.")
            continue
        print("")
        print("SCENARIO: " + scenario["title"])
        print(outcome["response_text"])
        after_response(outcome)


def ask_route_for_demo():
    """Ask the two places for the search comparison (Enter keeps the default)."""
    places = tuple(data.CAMPUS_COORDINATES)
    print_wrapped("Places: " + ", ".join(places))
    chosen = []
    for label, default in (("From", "Main_Gate"), ("To", "AI_Lab")):
        answer = read_line("{} (Enter = {}): ".format(label, default))
        if answer == "":
            chosen.append(default)
            continue
        try:
            chosen.append(match_option(answer, places, label, data.LOCATION_ALIASES))
        except ValueError as error:
            print("   {}  Using {} instead.".format(error, default))
            chosen.append(default)
    return chosen


def module_menu():
    """Menu action 3: demonstrations that show how each AI module works inside."""
    while True:
        print("")
        print("-" * WIDTH)
        print(" MODULE DEMONSTRATIONS")
        print("-" * WIDTH)
        print("  1) Search: algorithm policy and comparison of all algorithms")
        print("  2) Logic / KB: facts, rules, chaining trace, proofs, rejection")
        print("  3) Logic / KB: ask your own query, e.g. UsesLab(Ali, Lab1)")
        print("  4) CSP: the scheduling problem and the effect of the heuristics")
        print("  5) ANN: training report and sample predictions")
        print("  6) ANN: train both networks again from scratch")
        print("  0) Back")
        try:
            answer = read_line("Choose: ")
            if answer == "0":
                return
            if answer == "1":
                source, destination = ask_route_for_demo()
                module_demos.show_search_demo(source, destination)
            elif answer == "2":
                module_demos.show_logic_demo()
            elif answer == "3":
                query = read_line("Query (Predicate(arg, arg)): ")
                module_demos.run_custom_query(query)
            elif answer == "4":
                module_demos.show_csp_demo()
            elif answer == "5":
                module_demos.show_ann_demo()
            elif answer == "6":
                module_demos.show_ann_demo(retrain=True)
            else:
                print("Please choose a number from the list.")
                continue
        except FormCancelled:
            return
        pause()


def prepare_models():
    """
    Make sure the ANN is trained before the first request arrives.
    The first run trains the networks (a few seconds); later runs load the
    saved weights instantly.
    """
    print("Preparing the ANN priority models...")
    predictor = ann_priority.get_predictor()
    if predictor.loaded_from_cache:
        print("ANN models loaded from trained_model.json.")
    else:
        print("ANN models trained (MLP test accuracy {:.1%}) and saved.".format(
            predictor.metrics["mlp_test_accuracy"]))


def main_menu():
    """Show the main menu until the user chooses to exit."""
    while True:
        print("")
        print("=" * WIDTH)
        print(" SMART CAMPUS AI DECISION SUPPORT AND AUTOMATION SYSTEM")
        print("=" * WIDTH)
        print("  1) Submit a new request")
        print("  2) Run prepared demo scenarios")
        print("  3) Module demonstrations (how each AI module works)")
        print("  4) View campus map, knowledge base and timetable")
        print("  5) Reset the timetable (clear confirmed bookings)")
        print("  6) Open the visual campus map")
        print("  0) Exit")
        try:
            answer = read_line("Choose: ")
        except FormCancelled:
            answer = "0"
        if answer == "1":
            submit_request_flow()
        elif answer == "2":
            scenario_menu()
        elif answer == "3":
            module_menu()
        elif answer == "4":
            module_demos.show_campus_overview()
            pause()
        elif answer == "5":
            csp_scheduler.reset_bookings()
            logic_kb.reset_knowledge_base()
            print("Timetable cleared. All groups are unbooked again.")
        elif answer == "6":
            open_visual_map(_session["last_route"])
        elif answer == "0":
            print("Goodbye.")
            return
        else:
            print("Please choose a number from the menu.")


def main(arguments):
    """
    Start the program. Command-line switches run the demonstrations without
    the menu; with no switch the interactive menu is shown.
    Returns the exit code (0 = finished normally).
    """
    try:
        if "--demo" in arguments:
            prepare_models()
            demo_scenarios.run_all_scenarios()
        elif "--modules" in arguments:
            module_demos.run_all_module_demos()
        elif "--map" in arguments:
            open_visual_map()
        elif arguments and arguments[0] in ("-h", "--help"):
            print(__doc__)
        else:
            prepare_models()
            main_menu()
    except Exception as error:  # last safety net: never show a raw crash to the user
        print("")
        print("An unexpected problem stopped the program: {}".format(error))
        print("Please start it again. If it keeps happening, delete trained_model.json.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
