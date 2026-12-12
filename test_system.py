"""
test_system.py
==============
Automated checks for every module and for the complete system.

Run with:
    python -m unittest test_system -v

The tests prove the properties the project brief asks for:
    - bad forms are refused instead of crashing the system
    - the router sends each request type through the correct pipeline
    - A* and UCS always return the optimal route, BFS the fewest stops
    - the knowledge base entails exactly what the rules justify
    - the CSP solution breaks no constraint
    - the ANN reaches a useful accuracy and never approves a request
"""

import itertools
import unittest

import ann_priority
import campus_data as data
import csp_scheduler
import demo_scenarios
import logic_kb
import search_navigation
from campus_system import handle_request
from preprocessing import ValidationError, preprocess_request
from request_router import select_pipeline


class PreprocessingTests(unittest.TestCase):
    """Module 1: validation, normalisation, type detection, feature vector."""

    def test_values_are_normalised(self):
        """Untidy spelling is cleaned into the standard names."""
        request = preprocess_request({"user_name": "dr. khan", "role": "instructor",
                                      "request_type": "navigation", "source": "main gate",
                                      "destination": "lab1", "route_mode": "unweighted"})
        self.assertEqual(request.user_name, "DrKhan")
        self.assertEqual(request.role, "Instructor")
        self.assertEqual(request.request_type, "Navigation_Only")
        self.assertEqual(request.source, "Main_Gate")
        self.assertEqual(request.destination, "AI_Lab")
        self.assertEqual(request.route_mode, "Fewest_Stops")

    def test_all_problems_are_reported_together(self):
        """A bad form raises ValidationError listing every mistake."""
        with self.assertRaises(ValidationError) as caught:
            preprocess_request({"user_name": "Ali", "role": "Visitor",
                                "request_type": "Full_Service_Request", "group_id": "G9",
                                "source": "Moon", "severity": "9", "time_sensitivity": "x",
                                "crowd_level": "3", "distance": "50",
                                "eligibility_flag": "perhaps"})
        self.assertGreaterEqual(len(caught.exception.problems), 6)

    def test_missing_required_field(self):
        """A navigation request without a destination is refused."""
        with self.assertRaises(ValidationError):
            preprocess_request({"user_name": "Ali", "role": "Student",
                                "request_type": "Navigation_Only", "source": "Library"})

    def test_non_dictionary_form_is_refused(self):
        """Anything that is not a structured form is refused, not crashed on."""
        for bad_form in (None, "hello", 42, ["a", "b"]):
            with self.assertRaises(ValidationError):
                preprocess_request(bad_form)

    def test_request_type_is_detected(self):
        """When the type is left empty it is detected from the filled fields."""
        request = preprocess_request({"user_name": "Ali", "role": "Student",
                                      "group_id": "G1"})
        self.assertEqual(request.request_type, "Booking_or_Scheduling")

    def test_feature_vector_only_for_ann_requests(self):
        """The 7-number ANN input is built only when the pipeline uses the ANN."""
        navigation = preprocess_request({"user_name": "Ali", "role": "Student",
                                         "request_type": "Navigation_Only",
                                         "source": "Library", "destination": "Hostel"})
        self.assertIsNone(navigation.feature_vector)
        urgent = preprocess_request({"user_name": "Ali", "role": "Student",
                                     "request_type": "Urgent_Service_Request",
                                     "group_id": "G1", "severity": "5",
                                     "time_sensitivity": "1", "crowd_level": "3",
                                     "distance": "10", "eligibility_flag": "no"})
        self.assertEqual(urgent.feature_vector, [0.0, 1.0, 1.0, 0.0, 0.5, 1.0, 0.0])


class RouterTests(unittest.TestCase):
    """Module 2: the request type decides the pipeline."""

    def _pipeline(self, form):
        """Preprocess a form and return the pipeline the router selects."""
        return select_pipeline(preprocess_request(form))[0]

    def test_pipelines(self):
        """Each request type gets exactly the modules it needs."""
        ratings = {"severity": "3", "time_sensitivity": "3", "crowd_level": "3",
                   "distance": "3", "eligibility_flag": "yes"}
        base = {"user_name": "Ali", "role": "Student"}
        self.assertEqual(self._pipeline(dict(base, request_type="Navigation_Only",
                                             source="Library", destination="Hostel")),
                         ["SEARCH"])
        self.assertEqual(self._pipeline(dict(base, request_type="Eligibility_Check",
                                             check_type="Lab_Access")), ["LOGIC"])
        self.assertEqual(self._pipeline(dict(base, request_type="Booking_or_Scheduling",
                                             group_id="G1")), ["LOGIC", "CSP"])
        self.assertEqual(self._pipeline(dict(base, request_type="Booking_or_Scheduling",
                                             group_id="G1", need_route="yes",
                                             source="Library")), ["LOGIC", "CSP", "SEARCH"])
        self.assertEqual(self._pipeline(dict(base, request_type="Urgent_Service_Request",
                                             group_id="G1", **ratings)),
                         ["ANN", "LOGIC", "CSP"])
        self.assertEqual(self._pipeline(dict(base, request_type="Full_Service_Request",
                                             group_id="G1", source="Library", **ratings)),
                         ["ANN", "LOGIC", "CSP", "SEARCH"])


class SearchTests(unittest.TestCase):
    """Module 6: optimality of the operational algorithms on every route."""

    def test_heuristic_is_consistent_for_every_goal(self):
        """The scaled heuristic is consistent; the raw one is not."""
        for goal in search_navigation.GRAPH:
            self.assertTrue(search_navigation.heuristic_is_consistent(goal)[0])
        self.assertFalse(search_navigation.heuristic_is_consistent("Hostel", 1.0)[0])

    def test_all_pairs(self):
        """A*, UCS and RBFS agree on cost; BFS, IDS and Bidirectional on stops."""
        for start, goal in itertools.permutations(search_navigation.GRAPH, 2):
            results = {result.algorithm: result
                       for result in search_navigation.compare_algorithms(start, goal)}
            optimal = results["UCS"].cost
            self.assertAlmostEqual(results["A*"].cost, optimal)
            self.assertAlmostEqual(results["RBFS"].cost, optimal)
            self.assertLessEqual(results["A*"].nodes_expanded, results["UCS"].nodes_expanded)
            fewest = results["BFS"].stops
            self.assertEqual(results["IDS"].stops, fewest)
            self.assertEqual(results["Bidirectional BFS"].stops, fewest)
            self.assertGreaterEqual(results["DFS"].stops, fewest)
            self.assertGreaterEqual(results["Greedy Best-First"].cost, optimal)

    def test_policy(self):
        """BFS for unweighted, A* for weighted, UCS when no heuristic is usable."""
        self.assertEqual(search_navigation.select_algorithm("Fewest_Stops", "Library")[0], "BFS")
        self.assertEqual(search_navigation.select_algorithm("Shortest_Distance",
                                                            "Library")[0], "A*")
        self.assertEqual(search_navigation.select_algorithm(
            "Shortest_Distance", "Library", use_heuristic=False)[0], "UCS")
        self.assertEqual(search_navigation.select_algorithm(
            "Shortest_Distance", "Hostel", heuristic_scale=1.0)[0], "UCS")

    def test_known_route_and_bad_place(self):
        """A known shortest route is found; an unknown place raises SearchError."""
        route = search_navigation.find_route("Main_Gate", "AI_Lab")
        self.assertEqual(route["result"].path,
                         ["Main_Gate", "Parking", "Science_Block", "AI_Lab"])
        self.assertEqual(route["result"].cost, 6)
        with self.assertRaises(search_navigation.SearchError):
            search_navigation.find_route("Main_Gate", "Atlantis")


class LogicTests(unittest.TestCase):
    """Module 4: entailment, proofs and explanations."""

    def setUp(self):
        """Every test starts from the original knowledge base."""
        self.kb = logic_kb.reset_knowledge_base()

    def test_entailment_matches_the_rules(self):
        """Forward and backward chaining agree on every query."""
        expected = {
            ("Eligible", "Ali", "AI"): True,
            ("Eligible", "Sara", "AI"): False,
            ("Instructor", "DrKhan", "AI"): True,
            ("UsesLab", "Ali", "Lab1"): True,
            ("UsesLab", "DrKhan", "Lab1"): True,
            ("UsesLab", "Sara", "Lab1"): False,
            ("CanBook", "MrAhmed", "Lab1"): True,
            ("CanBook", "Sara", "Lab1"): False,
            ("Eligible", "DrKhan", "AI"): False,
        }
        for query, answer in expected.items():
            self.assertEqual(self.kb.entails(query), answer, query)
            self.assertEqual(self.kb.prove_backward(query), answer, query)

    def test_proof_and_explanation(self):
        """A proof names the rules used; a failure names the missing fact."""
        proof = " ".join(self.kb.build_proof(("UsesLab", "DrKhan", "Lab1")))
        self.assertIn("R2", proof)
        self.assertIn("R4", proof)
        self.assertEqual(self.kb.missing_fact_options(("Eligible", "Sara", "AI")),
                         [[("Completed", "Sara", "ProgrammingFundamentals")]])

    def test_adding_a_fact_changes_entailment(self):
        """New knowledge produces new conclusions."""
        self.kb.add_fact(("Completed", "Sara", "ProgrammingFundamentals"))
        self.assertTrue(self.kb.entails(("Eligible", "Sara", "AI")))

    def test_bad_knowledge_is_refused(self):
        """Facts with variables and unsafe rules are refused."""
        with self.assertRaises(logic_kb.KnowledgeBaseError):
            self.kb.add_fact(("Student", "x"))
        with self.assertRaises(logic_kb.KnowledgeBaseError):
            self.kb.add_rule({"name": "Bad", "premises": (("Student", "x"),),
                              "conclusion": ("Eligible", "x", "y")})
        with self.assertRaises(logic_kb.KnowledgeBaseError):
            logic_kb.parse_atom("not a query")


class CspTests(unittest.TestCase):
    """Module 5: the schedule never breaks a constraint."""

    def setUp(self):
        """Every test starts with an empty timetable."""
        csp_scheduler.reset_bookings()

    def test_every_strategy_finds_a_valid_solution(self):
        """All solver settings solve the problem; heuristics reduce backtracking."""
        rows = csp_scheduler.compare_strategies()
        for row in rows:
            self.assertIsNotNone(row["solution"])
            self.assertEqual(csp_scheduler.build_slot_problem().violations(row["solution"]), [])
        self.assertLess(rows[-1]["stats"]["backtracks"], rows[0]["stats"]["backtracks"])

    def test_booking_all_groups_in_any_order(self):
        """Whatever the order and priorities, the final timetable is conflict-free."""
        priorities = (None, "Urgent", "High", "Normal", "Low", "Urgent")
        for order in itertools.permutations(data.CSP_GROUPS):
            csp_scheduler.reset_bookings()
            for group, priority in zip(order, priorities):
                result = csp_scheduler.schedule_session(group, priority)
                self.assertTrue(result["success"], (order, group))
            bookings = csp_scheduler.get_confirmed_bookings()
            self.assertEqual(len(bookings), len(data.CSP_GROUPS))
            self.assertEqual(csp_scheduler.verify_timetable(bookings), [])

    def test_precedence_and_priority(self):
        """G3 can never take the first slot; an urgent G4 gets the earliest slot."""
        blocked = csp_scheduler.schedule_session("G3", None, preferred_slot=1)
        self.assertNotEqual(blocked["slot"], 1)
        self.assertTrue(blocked["attempt_notes"])
        csp_scheduler.reset_bookings()
        self.assertEqual(csp_scheduler.schedule_session("G4", "Urgent")["slot"], 1)

    def test_bad_group_is_refused(self):
        """An unknown group raises SchedulingError."""
        with self.assertRaises(csp_scheduler.SchedulingError):
            csp_scheduler.schedule_session("G99")


class AnnTests(unittest.TestCase):
    """Module 3: accuracy and sensible behaviour of both networks."""

    @classmethod
    def setUpClass(cls):
        """Load (or train) the networks once for all ANN tests."""
        cls.predictor = ann_priority.get_predictor()

    def test_accuracy(self):
        """Both networks clearly beat guessing on unseen examples."""
        self.assertGreaterEqual(self.predictor.metrics["mlp_test_accuracy"], 0.85)
        self.assertGreaterEqual(self.predictor.metrics["perceptron_test_accuracy"], 0.90)

    def test_extreme_cases(self):
        """A critical request is Urgent, a trivial one is Low."""
        from preprocessing import encode_features
        high = self.predictor.predict(encode_features("Student", "Urgent_Service_Request",
                                                      5, 5, 5, 8.0, 1))
        low = self.predictor.predict(encode_features("Student", "Full_Service_Request",
                                                     1, 1, 1, 1.0, 1))
        self.assertEqual(high["priority"], "Urgent")
        self.assertTrue(high["perceptron_urgent"])
        self.assertEqual(low["priority"], "Low")
        self.assertFalse(low["perceptron_urgent"])
        self.assertAlmostEqual(sum(high["probabilities"].values()), 1.0)

    def test_bad_input_is_refused(self):
        """Wrong-sized or unscaled feature vectors raise ValueError."""
        for bad_vector in (None, [0.5] * 6, [5, 0, 0, 0, 0, 0, 0]):
            with self.assertRaises(ValueError):
                self.predictor.predict(bad_vector)


class EndToEndTests(unittest.TestCase):
    """The complete lifecycle, through the single doorway handle_request()."""

    def test_prepared_scenarios_end_as_designed(self):
        """Every prepared scenario finishes with its expected status."""
        summary = demo_scenarios.run_all_scenarios(show=lambda text: None)
        for title, expected, actual in summary:
            self.assertEqual(actual, expected, title)

    def test_urgent_priority_never_overrides_logic(self):
        """An Urgent rating cannot turn a rejection into an approval."""
        csp_scheduler.reset_bookings()
        outcome = handle_request({"user_name": "Sara", "role": "Student",
                                  "request_type": "Full_Service_Request", "group_id": "G5",
                                  "source": "Library", "severity": "5",
                                  "time_sensitivity": "5", "crowd_level": "5",
                                  "distance": "9", "eligibility_flag": "yes"})
        execution = outcome["execution"]
        self.assertEqual(execution["ann"]["priority"], "Urgent")
        self.assertEqual(outcome["status"], "REJECTED")
        self.assertIsNone(execution["csp"])
        self.assertIsNone(execution["search"])
        self.assertEqual(execution["skipped"], ["CSP", "SEARCH"])
        self.assertEqual(csp_scheduler.get_confirmed_bookings(), {})

    def test_full_service_route_leads_to_assigned_room(self):
        """The Search destination is exactly the room the CSP assigned."""
        csp_scheduler.reset_bookings()
        outcome = handle_request({"user_name": "Ali", "role": "Student",
                                  "request_type": "Full_Service_Request", "group_id": "G1",
                                  "source": "Hostel", "severity": "3",
                                  "time_sensitivity": "3", "crowd_level": "3",
                                  "distance": "4", "eligibility_flag": "yes"})
        execution = outcome["execution"]
        self.assertEqual(outcome["status"], "COMPLETED")
        self.assertEqual(execution["executed"], ["ANN", "LOGIC", "CSP", "SEARCH"])
        self.assertEqual(execution["search"]["destination"], execution["csp"]["room"])
        self.assertEqual(execution["search"]["result"].path[-1], execution["csp"]["room"])

    def test_garbage_never_crashes(self):
        """Nonsense input always produces an INVALID response, never an exception."""
        for garbage in (None, {}, {"user_name": ""}, {"role": 5, "request_type": []},
                        {"user_name": "Ali", "role": "Student", "request_type": "Teleport"}):
            outcome = handle_request(garbage)
            self.assertEqual(outcome["status"], "INVALID")
            self.assertIn("NOT ACCEPTED", outcome["response_text"])


class MapViewTests(unittest.TestCase):
    """Visual map add-on: its helpers and, when a display exists, the window itself."""

    @classmethod
    def setUpClass(cls):
        """Load the map module; skip these tests where tkinter is not installed."""
        try:
            import campus_map_view
        except ImportError:
            raise unittest.SkipTest("tkinter is not installed")
        cls.view = campus_map_view

    def test_every_algorithm_choice_runs(self):
        """Each entry of the Algorithm list returns a route and its exploration order."""
        for choice in self.view.ALGORITHMS:
            result, reason = self.view.run_algorithm(choice, "Main_Gate", "AI_Lab")
            self.assertTrue(result.found, choice)
            self.assertTrue(reason)
            self.assertEqual(result.nodes_expanded, len(result.expanded_order))
        with self.assertRaises(ValueError):
            self.view.run_algorithm("Magic", "Main_Gate", "AI_Lab")

    def test_positions_and_clicks(self):
        """Every place has its own spot, and a click on that spot selects the place."""
        self.view.set_zoom(1.0)
        positions = {place: self.view.canvas_position(place)
                     for place in data.CAMPUS_COORDINATES}
        self.assertEqual(len(set(positions.values())), len(positions))
        for place, (x, y) in positions.items():
            self.assertEqual(self.view.nearest_place(x + 3, y - 3), place)
        self.assertIsNone(self.view.nearest_place(-200, -200))
        self.assertEqual(self.view.choose_zoom(1920, 1080), 1.0)
        self.assertEqual(self.view.choose_zoom(300, 200), 0.7)

    def test_window_actions(self):
        """The window finds, animates, compares, reacts to clicks and clears."""
        import tkinter
        try:
            root = tkinter.Tk()
        except tkinter.TclError:
            self.skipTest("no display is available")
        root.withdraw()
        try:
            window = self.view.CampusMapWindow(root)
            window.source.set("Main_Gate")
            window.destination.set("AI_Lab")
            window.find_route()
            self.assertEqual(window.result.path[-1], "AI_Lab")
            self.assertTrue(window.show_path)

            window.algorithm.set("BFS")
            window.animate_search()
            self.assertFalse(window.show_path)
            while window.animation_job is not None:
                root.after_cancel(window.animation_job)
                window._animation_step()
            self.assertTrue(window.show_path)
            self.assertEqual(window.explored, window.result.expanded_order)

            window.compare_all()
            window.clear()
            self.assertIsNone(window.result)

            for place in ("Hostel", "Exam_Hall"):
                x, y = self.view.canvas_position(place)
                window.on_canvas_click(type("Click", (), {"x": x, "y": y})())
            self.assertEqual(window.source.get(), "Hostel")
            self.assertEqual(window.destination.get(), "Exam_Hall")
            self.assertTrue(window.result.found)

            route = search_navigation.find_route("Hostel", "Seminar_Room")
            window.show_route(route)
            self.assertEqual(window.destination.get(), "Seminar_Room")
            self.assertEqual(window.result.cost, 7)
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main(verbosity=2)
