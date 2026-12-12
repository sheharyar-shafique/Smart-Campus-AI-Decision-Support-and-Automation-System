"""
campus_map_view.py
==================
VISUAL CAMPUS MAP  (optional add-on to Module 6, Search & Navigation)

Opens a window that draws the predefined campus map and lets the user SEE
what the Search module does:

    - the 13 locations at their real coordinates and the 19 paths with costs
    - a route found by the system policy or by any single algorithm
    - an animation of the search: places light up in the order the
      algorithm explores them, then the final route is drawn
    - a comparison of all algorithms on the chosen route
    - the rooms that hold confirmed bookings (from the CSP scheduler)

How to use the window:
    click one place on the map  -> it becomes the start
    click a second place        -> it becomes the destination, route is shown
    or pick both from the lists on the right and press a button

This file adds NO new intelligence. Every route comes from the functions of
search_navigation.py; this file only draws their results. It uses tkinter,
which is part of standard Python, so nothing has to be installed.
"""

import tkinter as tk
from tkinter import ttk

import campus_data as data
import csp_scheduler
import search_navigation

# ---------------------------------------------------------------------------
# LAYOUT AND COLOURS
# ---------------------------------------------------------------------------

CANVAS_WIDTH = 800        # sizes below are for zoom 1.0 (see choose_zoom)
CANVAS_HEIGHT = 580
MARGIN_LEFT = 62          # canvas x of map coordinate x = 0
MARGIN_TOP = 56           # canvas y of the highest map coordinate
SCALE_X = 63              # pixels per map unit, left to right
SCALE_Y = 88              # pixels per map unit, top to bottom
NODE_RADIUS = 12
CLICK_RADIUS = 24         # how close a click must be to select a place
PANEL_WIDTH = 350         # approximate width of the controls on the right

# Current zoom of the map. It is set once when the window opens so that the
# whole window also fits on a small screen (never below 0.7, never above 1.0).
_layout = {"zoom": 1.0}

# Highest y coordinate on the map (drawn at the top of the canvas).
MAP_TOP = max(y for _, y in data.CAMPUS_COORDINATES.values())

COLOURS = {
    "background": "#F7F9FC",
    "edge": "#9AA5B1",
    "edge_cost": "#4A5560",
    "route": "#1565C0",
    "node": "#FFF8DC",
    "node_outline": "#5F6B7A",
    "explored": "#FFD9A0",
    "exploring": "#F08C00",
    "route_node": "#BBDEFB",
    "start": "#2E9E5B",
    "destination": "#D64545",
    "label": "#1F2933",
    "booking": "#6A3FB5",
}

LABEL_FONT = ("Segoe UI", 9, "bold")
SMALL_FONT = ("Segoe UI", 8)
NUMBER_FONT = ("Segoe UI", 8, "bold")
TITLE_FONT = ("Segoe UI", 10, "bold")
MONO_FONT = ("Consolas", 9)

# Where the name of a place is written, relative to its circle (x, y offset).
DEFAULT_LABEL_OFFSET = (0, 27)
LABEL_OFFSETS = {
    "Main_Gate": (-6, -27),
    "Parking": (0, -27),
    "Admin_Block": (0, -27),
    "Student_Services": (0, -27),
    "Exam_Hall": (0, -27),
    "Seminar_Room": (32, -26),
    "Library": (40, -21),
    "AI_Lab": (0, -27),
    "Medical_Center": (12, -27),
    "Cafeteria": (26, 27),
}

# Where the "booked" note of a room is written, relative to its circle.
BOOKING_OFFSETS = {
    "AI_Lab": (58, 25),
    "Seminar_Room": (36, 27),
}

# Paths drawn as a curve (x, y bend in pixels) because a straight line would
# run through another place: Admin_Block - Exam_Hall passes Student_Services.
EDGE_BENDS = {
    frozenset(("Admin_Block", "Exam_Hall")): (0, 74),
}

# Choices of the "Algorithm" list. The first two apply the system's own policy.
POLICY_SHORTEST = "System policy: shortest distance"
POLICY_FEWEST = "System policy: fewest stops"
SINGLE_ALGORITHMS = {
    "BFS": search_navigation.breadth_first_search,
    "DFS": search_navigation.depth_first_search,
    "IDS": search_navigation.iterative_deepening_search,
    "Bidirectional BFS": search_navigation.bidirectional_search,
    "UCS": search_navigation.uniform_cost_search,
    "Greedy Best-First": search_navigation.greedy_best_first_search,
    "A*": search_navigation.a_star_search,
    "RBFS": search_navigation.recursive_best_first_search,
}
ALGORITHMS = (POLICY_SHORTEST, POLICY_FEWEST) + tuple(SINGLE_ALGORITHMS)

WELCOME_LINES = (
    "Click a place on the map to set the start, then click a second place "
    "for the destination.",
    "",
    "Find route      shows the route and every place the algorithm explored.",
    "Animate search  replays the exploration step by step.",
    "Compare all     runs every algorithm on the same route.",
)


# ---------------------------------------------------------------------------
# HELPERS WITHOUT ANY WINDOW (easy to test)
# ---------------------------------------------------------------------------

def choose_zoom(screen_width, screen_height):
    """
    Decide how large the map is drawn so that the whole window fits on the
    screen: 1.0 on a normal screen, smaller (down to 0.7) on a small one.
    """
    fit_width = (screen_width - PANEL_WIDTH - 60) / float(CANVAS_WIDTH)
    fit_height = (screen_height - 120) / float(CANVAS_HEIGHT)
    return max(0.7, min(1.0, fit_width, fit_height))


def set_zoom(zoom):
    """Remember the zoom used by every drawing function."""
    _layout["zoom"] = float(zoom)


def scaled(pixels):
    """Scale a size given for zoom 1.0 to the current zoom."""
    return int(round(pixels * _layout["zoom"]))


def canvas_position(place):
    """Convert the map coordinates of a place into canvas pixels (y grows downward)."""
    x, y = data.CAMPUS_COORDINATES[place]
    zoom = _layout["zoom"]
    return ((MARGIN_LEFT + x * SCALE_X) * zoom,
            (MARGIN_TOP + (MAP_TOP - y) * SCALE_Y) * zoom)


def nearest_place(x, y):
    """
    Return the place whose circle is closest to a clicked canvas point,
    or None when the click was not near any place.
    """
    best_place, best_distance = None, None
    for place in data.CAMPUS_COORDINATES:
        place_x, place_y = canvas_position(place)
        distance = ((place_x - x) ** 2 + (place_y - y) ** 2) ** 0.5
        if best_distance is None or distance < best_distance:
            best_place, best_distance = place, distance
    return best_place if best_distance is not None and best_distance <= CLICK_RADIUS else None


def edge_geometry(place_a, place_b):
    """
    Return (list of canvas points of the path line, x and y of its cost label).
    Most paths are straight; the ones listed in EDGE_BENDS are curved.
    """
    x1, y1 = canvas_position(place_a)
    x2, y2 = canvas_position(place_b)
    middle_x, middle_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    bend = EDGE_BENDS.get(frozenset((place_a, place_b)))
    if bend is None:
        return [x1, y1, x2, y2], middle_x, middle_y
    bend_x, bend_y = bend[0] * _layout["zoom"], bend[1] * _layout["zoom"]
    return ([x1, y1, middle_x + bend_x, middle_y + bend_y, x2, y2],
            middle_x + bend_x / 2.0, middle_y + bend_y / 2.0)


def bookings_by_room():
    """
    Group the confirmed bookings of the CSP scheduler by room:
    {room: ["G4 S1", "G1 S2"]}, sorted by time slot.
    """
    rooms = {}
    for group, (slot, room) in sorted(csp_scheduler.get_confirmed_bookings().items(),
                                      key=lambda item: (item[1][0], item[0])):
        rooms.setdefault(room, []).append("{} S{}".format(group, slot))
    return rooms


def run_algorithm(choice, source, destination):
    """
    Run the algorithm chosen in the list and return (SearchResult, reason).
    The two "System policy" choices let search_navigation pick the algorithm
    exactly as it does for real requests.
    """
    if choice == POLICY_SHORTEST:
        route = search_navigation.find_route(source, destination, "Shortest_Distance")
        return route["result"], route["reason"]
    if choice == POLICY_FEWEST:
        route = search_navigation.find_route(source, destination, "Fewest_Stops")
        return route["result"], route["reason"]
    if choice in SINGLE_ALGORITHMS:
        return (SINGLE_ALGORITHMS[choice](source, destination),
                "chosen by hand for comparison (this is not the system policy)")
    raise ValueError("Unknown algorithm choice '{}'.".format(choice))


def describe_result(result, source, destination, reason):
    """Lines of text describing one search result for the result box."""
    lines = ["From {} to {}".format(source, destination),
             "Algorithm : {}".format(result.algorithm),
             "Why       : {}".format(reason)]
    if not result.found:
        lines.append("No route was found ({}).".format(result.note))
    elif result.stops == 0:
        lines.append("You are already at {}.".format(destination))
    else:
        lines.append("Path      : " + " > ".join(result.path))
        lines.append("Stops     : {}".format(result.stops))
        lines.append("Cost      : {}".format(result.cost))
    lines.append("Explored  : {} place(s)".format(result.nodes_expanded))
    if result.expanded_order:
        lines.append("Order     : " + ", ".join(
            "{} {}".format(number, place)
            for number, place in enumerate(result.expanded_order, 1)))
    if result.note:
        lines.append("Note      : " + result.note)
    return lines


def comparison_lines(source, destination):
    """Lines of the table comparing every algorithm on one route."""
    results = search_navigation.compare_algorithms(source, destination)
    lines = ["Comparison: {} to {}".format(source, destination),
             "{:<19}{:>6}{:>6}{:>9}".format("Algorithm", "Stops", "Cost", "Explored"),
             "-" * 40]
    for result in results:
        if result.found:
            lines.append("{:<19}{:>6}{:>6}{:>9}".format(
                result.algorithm, result.stops, result.cost, result.nodes_expanded))
        else:
            lines.append("{:<19}{:>6}{:>6}{:>9}".format(
                result.algorithm, "-", "-", result.nodes_expanded))
    by_name = {result.algorithm: result for result in results}
    lines.append("Lowest cost  : {} (UCS, A*, RBFS)".format(by_name["UCS"].cost))
    lines.append("Fewest stops : {} (BFS, IDS, Bidirectional)".format(by_name["BFS"].stops))
    lines.append("A* explored {} place(s), UCS explored {}.".format(
        by_name["A*"].nodes_expanded, by_name["UCS"].nodes_expanded))
    return lines


# ---------------------------------------------------------------------------
# THE WINDOW
# ---------------------------------------------------------------------------

class CampusMapWindow:
    """The map window: the campus canvas on the left, controls and results on the right."""

    def __init__(self, root, route=None):
        """
        Build the window inside the given tkinter root.
        'route' is an optional route dictionary from search_navigation.find_route
        (for example the route of the request just answered); it is shown at once.
        """
        self.root = root
        self.places = list(data.CAMPUS_COORDINATES)
        self.source = tk.StringVar(master=root, value="")
        self.destination = tk.StringVar(master=root, value="")
        self.algorithm = tk.StringVar(master=root, value=POLICY_SHORTEST)
        self.delay = tk.IntVar(master=root, value=450)
        self.result = None          # SearchResult currently shown
        self.reason = ""            # why its algorithm was used
        self.explored = []          # places already shown as explored
        self.current = None         # place being explored in this animation step
        self.show_path = False      # draw the final route?
        self.pending_steps = []     # places still to be shown by the animation
        self.total_steps = 0
        self.animation_job = None   # id of the scheduled animation step

        root.title("Smart Campus AI - Visual Campus Map")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.close)
        set_zoom(choose_zoom(root.winfo_screenwidth(), root.winfo_screenheight()))
        self._build_layout()
        self.refresh_bookings()
        if route is not None:
            self.show_route(route)
        else:
            self.draw_map()
            self._write_info(WELCOME_LINES)

    # ------------------------------------------------------------ layout

    def _build_layout(self):
        """Create the canvas, the selection lists, the buttons and the result box."""
        self.canvas = tk.Canvas(self.root, width=scaled(CANVAS_WIDTH),
                                height=scaled(CANVAS_HEIGHT), bg=COLOURS["background"],
                                highlightthickness=1, highlightbackground="#C5CDD6")
        self.canvas.grid(row=0, column=0, padx=(8, 4), pady=8)
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        panel = ttk.Frame(self.root, padding=(6, 8, 10, 8))
        panel.grid(row=0, column=1, sticky="n")

        ttk.Label(panel, text="Route", font=TITLE_FONT).grid(
            row=0, column=0, columnspan=2, sticky="w")
        choices = (("From", self.source, self.places),
                   ("To", self.destination, self.places),
                   ("Algorithm", self.algorithm, ALGORITHMS))
        for row, (caption, variable, values) in enumerate(choices, 1):
            ttk.Label(panel, text=caption).grid(row=row, column=0, sticky="w", pady=3)
            box = ttk.Combobox(panel, textvariable=variable, values=list(values),
                               state="readonly", width=31)
            box.grid(row=row, column=1, sticky="w", padx=(8, 0), pady=2)
            box.bind("<<ComboboxSelected>>", self.on_selection_changed)

        ttk.Label(panel, text="Step (ms)").grid(row=4, column=0, sticky="w")
        tk.Scale(panel, from_=100, to=1200, resolution=50, orient="horizontal",
                 variable=self.delay, length=205, showvalue=True).grid(
            row=4, column=1, sticky="w", padx=(8, 0))

        buttons = ttk.Frame(panel)
        buttons.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(6, 8))
        actions = (("Find route", self.find_route), ("Animate search", self.animate_search),
                   ("Compare all", self.compare_all), ("Clear", self.clear))
        for position, (caption, command) in enumerate(actions):
            buttons.columnconfigure(position % 2, weight=1)
            ttk.Button(buttons, text=caption, command=command).grid(
                row=position // 2, column=position % 2, sticky="ew", padx=2, pady=2)

        ttk.Label(panel, text="Result", font=TITLE_FONT).grid(
            row=6, column=0, columnspan=2, sticky="w")
        result_frame = ttk.Frame(panel)
        result_frame.grid(row=7, column=0, columnspan=2, sticky="w", pady=(2, 8))
        self.info = tk.Text(result_frame, width=44, height=15, wrap="word", font=MONO_FONT,
                            state="disabled", relief="solid", borderwidth=1,
                            padx=6, pady=5)
        scrollbar = ttk.Scrollbar(result_frame, orient="vertical", command=self.info.yview)
        self.info.configure(yscrollcommand=scrollbar.set)
        self.info.grid(row=0, column=0)
        scrollbar.grid(row=0, column=1, sticky="ns")

        ttk.Label(panel, text="Confirmed bookings (from the CSP scheduler)",
                  font=TITLE_FONT).grid(row=8, column=0, columnspan=2, sticky="w")
        self.bookings_label = ttk.Label(panel, text="", justify="left", font=MONO_FONT)
        self.bookings_label.grid(row=9, column=0, columnspan=2, sticky="w", pady=(2, 0))

    # ----------------------------------------------------------- drawing

    def _draw_boxed_text(self, x, y, text, font, colour):
        """Write text on a background-coloured box so lines never cross the letters."""
        text_id = self.canvas.create_text(x, y, text=text, font=font, fill=colour)
        left, top, right, bottom = self.canvas.bbox(text_id)
        box_id = self.canvas.create_rectangle(left - 2, top - 1, right + 2, bottom + 1,
                                              fill=COLOURS["background"], outline="")
        self.canvas.tag_raise(text_id, box_id)

    def _draw_edge(self, place_a, place_b, on_route):
        """Draw one path between two places; route paths are thick and blue."""
        points, _, _ = edge_geometry(place_a, place_b)
        self.canvas.create_line(*points, smooth=True,
                                fill=COLOURS["route"] if on_route else COLOURS["edge"],
                                width=5 if on_route else 2, capstyle="round")

    def _draw_node(self, place, order_number, booked_groups):
        """
        Draw one place: its circle (coloured by its state), the order in
        which it was explored, its name and, for a room, its bookings.
        """
        x, y = canvas_position(place)
        on_route = (self.show_path and self.result is not None
                    and place in self.result.path)
        if place == self.current:
            fill = COLOURS["exploring"]
        elif on_route:
            fill = COLOURS["route_node"]
        elif order_number is not None:
            fill = COLOURS["explored"]
        else:
            fill = COLOURS["node"]

        outline, width = COLOURS["node_outline"], 2
        if place == self.source.get():
            outline, width = COLOURS["start"], 4
        elif place == self.destination.get():
            outline, width = COLOURS["destination"], 4

        if booked_groups:
            ring = NODE_RADIUS + 6
            self.canvas.create_oval(x - ring, y - ring, x + ring, y + ring,
                                    outline=COLOURS["booking"], width=2, dash=(3, 2))
        self.canvas.create_oval(x - NODE_RADIUS, y - NODE_RADIUS, x + NODE_RADIUS,
                                y + NODE_RADIUS, fill=fill, outline=outline, width=width)
        if order_number is not None:
            self.canvas.create_text(x, y, text=str(order_number), font=NUMBER_FONT,
                                    fill=COLOURS["label"])

        offset_x, offset_y = LABEL_OFFSETS.get(place, DEFAULT_LABEL_OFFSET)
        self._draw_boxed_text(x + offset_x, y + offset_y, place.replace("_", " "),
                              LABEL_FONT, COLOURS["label"])
        if booked_groups:
            offset_x, offset_y = BOOKING_OFFSETS.get(place, (0, 46))
            self._draw_boxed_text(x + offset_x, y + offset_y,
                                  "booked: " + ", ".join(booked_groups),
                                  SMALL_FONT, COLOURS["booking"])

    def _draw_legend(self):
        """Draw the colour key along the bottom of the canvas."""
        entries = (
            ("Start", COLOURS["node"], COLOURS["start"], 3, None),
            ("Destination", COLOURS["node"], COLOURS["destination"], 3, None),
            ("Being explored", COLOURS["exploring"], COLOURS["node_outline"], 2, None),
            ("Explored (number = order)", COLOURS["explored"], COLOURS["node_outline"], 2,
             None),
            ("On the route", COLOURS["route_node"], COLOURS["node_outline"], 2, None),
            ("Room with bookings", COLOURS["background"], COLOURS["booking"], 2, (3, 2)),
        )
        right_edge = scaled(CANVAS_WIDTH) - 8
        x, y = 20, scaled(CANVAS_HEIGHT) - 34
        for caption, fill, outline, width, dash in entries:
            text_id = self.canvas.create_text(x + 13, y, text=caption, font=SMALL_FONT,
                                              fill=COLOURS["label"], anchor="w")
            if self.canvas.bbox(text_id)[2] > right_edge:
                # no room left on this row: continue on the second row
                x, y = 20, y + 18
                self.canvas.coords(text_id, x + 13, y)
            self.canvas.create_oval(x - 6, y - 6, x + 6, y + 6, fill=fill, outline=outline,
                                    width=width, dash=dash)
            x = self.canvas.bbox(text_id)[2] + 22
        if x + 60 > right_edge:
            x, y = 20, y + 18
        self.canvas.create_line(x - 6, y, x + 16, y, fill=COLOURS["route"], width=5)
        self.canvas.create_text(x + 22, y, text="Route", font=SMALL_FONT,
                                fill=COLOURS["label"], anchor="w")

    def draw_map(self):
        """Redraw the whole map for the current state (route, exploration, bookings)."""
        self.canvas.delete("all")
        route_edges = set()
        if self.show_path and self.result is not None and self.result.found:
            route_edges = {frozenset(pair) for pair in zip(self.result.path,
                                                           self.result.path[1:])}

        # 1. ordinary paths, 2. route paths on top, 3. cost labels, 4. places
        for place_a, place_b, _ in data.CAMPUS_EDGES:
            if frozenset((place_a, place_b)) not in route_edges:
                self._draw_edge(place_a, place_b, False)
        for place_a, place_b, _ in data.CAMPUS_EDGES:
            if frozenset((place_a, place_b)) in route_edges:
                self._draw_edge(place_a, place_b, True)
        for place_a, place_b, cost in data.CAMPUS_EDGES:
            _, label_x, label_y = edge_geometry(place_a, place_b)
            on_route = frozenset((place_a, place_b)) in route_edges
            self._draw_boxed_text(label_x, label_y, str(cost),
                                  NUMBER_FONT if on_route else SMALL_FONT,
                                  COLOURS["route"] if on_route else COLOURS["edge_cost"])

        order_numbers = {}
        for number, place in enumerate(self.explored, 1):
            order_numbers.setdefault(place, number)
        rooms = bookings_by_room()
        for place in self.places:
            self._draw_node(place, order_numbers.get(place), rooms.get(place))
        self._draw_legend()

    def _write_info(self, lines):
        """Replace the text of the result box."""
        self.info.configure(state="normal")
        self.info.delete("1.0", "end")
        self.info.insert("1.0", "\n".join(lines))
        self.info.configure(state="disabled")

    def refresh_bookings(self):
        """Show the bookings currently confirmed by the CSP scheduler."""
        bookings = csp_scheduler.get_confirmed_bookings()
        if not bookings:
            self.bookings_label.configure(text="No booking has been confirmed yet.")
            return
        lines = []
        for group, (slot, room) in sorted(bookings.items(),
                                          key=lambda item: (item[1][0], item[0])):
            lines.append("{}  Slot {} ({})  {}".format(
                group, slot, data.CSP_TIME_SLOTS[slot], room))
        self.bookings_label.configure(text="\n".join(lines))

    # ----------------------------------------------------------- actions

    def _cancel_animation(self):
        """Stop a running animation, if any."""
        if self.animation_job is not None:
            self.root.after_cancel(self.animation_job)
            self.animation_job = None
        self.pending_steps = []
        self.current = None

    def _reset_view(self):
        """Forget the displayed result (the chosen places are kept)."""
        self._cancel_animation()
        self.result = None
        self.reason = ""
        self.explored = []
        self.show_path = False

    def _selected_places(self):
        """Return (start, destination) or None, telling the user what is missing."""
        source, destination = self.source.get(), self.destination.get()
        if not source or not destination:
            self._write_info(["Choose a start and a destination first.", "",
                              "Click two places on the map, or use the From and To lists."])
            return None
        return source, destination

    def _run_selected(self):
        """
        Run the chosen algorithm for the chosen places and remember the result.
        Returns True on success; on any problem the message is shown instead.
        """
        places = self._selected_places()
        if places is None:
            return False
        self._cancel_animation()
        try:
            self.result, self.reason = run_algorithm(self.algorithm.get(), *places)
        except (search_navigation.SearchError, ValueError) as error:
            self._write_info([str(error)])
            return False
        return True

    def _show_final(self):
        """Show the finished result: everything explored plus the route."""
        self.current = None
        self.explored = list(self.result.expanded_order)
        self.show_path = True
        self.draw_map()
        self._write_info(describe_result(self.result, self.source.get(),
                                         self.destination.get(), self.reason))

    def find_route(self):
        """Button 'Find route': compute and show the route at once."""
        if self._run_selected():
            self._show_final()

    def animate_search(self):
        """Button 'Animate search': replay the exploration one place at a time."""
        if not self._run_selected():
            return
        self.explored = []
        self.show_path = False
        self.pending_steps = list(self.result.expanded_order)
        self.total_steps = len(self.pending_steps)
        self._animation_step()

    def _animation_step(self):
        """Show the next explored place, then schedule the following step."""
        self.animation_job = None
        if not self.pending_steps:
            self._show_final()
            return
        self.current = self.pending_steps.pop(0)
        self.explored.append(self.current)
        self.draw_map()
        self._write_info(["{} is searching from {} to {}".format(
            self.result.algorithm, self.source.get(), self.destination.get()), "",
            "Step {} of {}: exploring {}".format(len(self.explored), self.total_steps,
                                                 self.current)])
        self.animation_job = self.root.after(self.delay.get(), self._animation_step)

    def compare_all(self):
        """Button 'Compare all': run every algorithm on the chosen route."""
        places = self._selected_places()
        if places is None:
            return
        self._cancel_animation()
        try:
            self._write_info(comparison_lines(*places))
        except search_navigation.SearchError as error:
            self._write_info([str(error)])

    def clear(self):
        """Button 'Clear': forget the places and the result, show the plain map."""
        self._reset_view()
        self.source.set("")
        self.destination.set("")
        self.refresh_bookings()
        self.draw_map()
        self._write_info(WELCOME_LINES)

    def show_route(self, route):
        """
        Show a route that the system already computed for a request
        (the dictionary returned by search_navigation.find_route).
        """
        self._reset_view()
        self.source.set(route["source"])
        self.destination.set(route["destination"])
        self.algorithm.set(POLICY_FEWEST if route["route_mode"] == "Fewest_Stops"
                           else POLICY_SHORTEST)
        self.result = route["result"]
        self.reason = route["reason"]
        self._show_final()

    # ------------------------------------------------------------ events

    def on_selection_changed(self, _event=None):
        """A list selection changed: drop the old result and redraw the markers."""
        self._reset_view()
        self.draw_map()

    def on_canvas_click(self, event):
        """
        A click on the map: the first click sets the start, the second sets
        the destination and shows the route, a third click starts again.
        """
        place = nearest_place(event.x, event.y)
        if place is None:
            return
        if not self.source.get() or self.destination.get():
            self._reset_view()
            self.source.set(place)
            self.destination.set("")
            self.draw_map()
            self._write_info(["Start: {}".format(place), "",
                              "Now click the destination."])
        elif place != self.source.get():
            self.destination.set(place)
            self.find_route()

    def close(self):
        """Close the window cleanly (stops a running animation first)."""
        self._cancel_animation()
        self.root.destroy()


def open_map_window(route=None):
    """
    Open the visual campus map and wait until the user closes it.
    'route' may be the route of the request just answered, shown at once.
    Returns True if the window was shown, False if this computer cannot
    open a window (the reason is printed instead of crashing).
    """
    try:
        root = tk.Tk()
    except tk.TclError as error:
        print("The visual map cannot be opened on this computer: {}".format(error))
        return False

    def release_topmost():
        """Stop forcing the window above the others once it has appeared."""
        root.attributes("-topmost", False)

    CampusMapWindow(root, route)
    root.lift()
    root.attributes("-topmost", True)
    root.after(500, release_topmost)
    root.mainloop()
    return True
