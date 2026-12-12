"""
campus_data.py
==============
Central store of all PREDEFINED data used by the Smart Campus AI Decision
Support and Automation System.

Nothing in this file "thinks". It only holds the fixed information that the AI
modules work on, exactly as given in the project diagrams:

    1. Roles, request types and option lists
    2. Campus map (weighted graph + coordinates)        -> Search module
    3. Knowledge base facts and rules (first-order)     -> Logic / KB module
    4. Scheduling groups, slots, rooms and constraints  -> CSP module
    5. Feature order and encodings                      -> ANN module

Keeping the data in ONE place means every module reads the same map, the same
rules and the same encodings, so the modules can never disagree.
"""

# ---------------------------------------------------------------------------
# 1. USERS, ROLES AND REQUEST TYPES
# ---------------------------------------------------------------------------

# Roles supported by the system (Staff is the optional third role).
ROLES = ("Student", "Instructor", "Staff")

# The five canonical request types of the project brief.
REQUEST_TYPES = (
    "Navigation_Only",
    "Eligibility_Check",
    "Booking_or_Scheduling",
    "Urgent_Service_Request",
    "Full_Service_Request",
)

# How a route should be measured.
#   Shortest_Distance -> weighted campus graph   (A* or UCS)
#   Fewest_Stops      -> unweighted campus graph (BFS)
ROUTE_MODES = ("Shortest_Distance", "Fewest_Stops")

# Kinds of question an Eligibility_Check request can ask the knowledge base.
CHECK_TYPES = ("Course_Eligibility", "Lab_Access", "Booking_Permission")

# Priority classes predicted by the MLP, ordered from lowest to highest.
PRIORITY_LEVELS = ("Low", "Normal", "High", "Urgent")

# People the knowledge base knows about (used to normalise typed names).
KNOWN_USERS = ("Ali", "Sara", "DrKhan", "MrAhmed")

# ---------------------------------------------------------------------------
# 2. CAMPUS MAP  (from the "Campus weighted Graph" diagram)
# ---------------------------------------------------------------------------

# (x, y) position of every campus location. Used for the A* heuristic.
CAMPUS_COORDINATES = {
    "Main_Gate": (0, 4),
    "Parking": (2, 4),
    "Admin_Block": (3, 5),
    "Student_Services": (6, 5),
    "Exam_Hall": (8, 5),
    "Seminar_Room": (10, 4),
    "Library": (6, 2),
    "AI_Lab": (9, 2),
    "Science_Block": (7, 1),
    "Cafeteria": (4, 1),
    "Medical_Center": (1, 1),
    "Bus_Stop": (0, 1),
    "Hostel": (2, 0),
}

# Undirected paths between locations: (place A, place B, walking cost).
# The unweighted graph of the project uses the SAME connections and simply
# ignores the cost (every path counts as one step).
CAMPUS_EDGES = (
    ("Main_Gate", "Admin_Block", 4),
    ("Main_Gate", "Parking", 2),
    ("Main_Gate", "Bus_Stop", 1),
    ("Main_Gate", "Hostel", 5),
    ("Admin_Block", "Student_Services", 1),
    ("Admin_Block", "Exam_Hall", 2),
    ("Exam_Hall", "Seminar_Room", 1),
    ("Exam_Hall", "Science_Block", 3),
    ("Parking", "Bus_Stop", 2),
    ("Parking", "Science_Block", 3),
    ("Student_Services", "Library", 2),
    ("Seminar_Room", "Science_Block", 2),
    ("Library", "AI_Lab", 3),
    ("Library", "Cafeteria", 2),
    ("AI_Lab", "Science_Block", 1),
    ("Cafeteria", "Science_Block", 3),
    ("Hostel", "Cafeteria", 2),
    ("Bus_Stop", "Medical_Center", 2),
    ("Medical_Center", "Hostel", 3),
)

# Extra names a user may type for a location.
LOCATION_ALIASES = {
    "lab1": "AI_Lab",
    "lab": "AI_Lab",
    "gate": "Main_Gate",
    "clinic": "Medical_Center",
    "canteen": "Cafeteria",
}

# ---------------------------------------------------------------------------
# 3. KNOWLEDGE BASE  (from the "FOL" diagram)
# ---------------------------------------------------------------------------
# A fact is a tuple: (Predicate, argument1, argument2, ...).
# Convention used by the logic engine:
#     names starting with a CAPITAL letter are constants   (Ali, AI, Lab1)
#     names starting with a small letter are variables     (x)

KB_FACTS = (
    # --- facts given in the project diagram ---
    ("Student", "Ali"),
    ("Student", "Sara"),
    ("Completed", "Ali", "ProgrammingFundamentals"),
    ("Enrolled", "Ali", "AI"),
    ("Teaches", "DrKhan", "AI"),
    # --- extension fact: one member of the optional Staff role ---
    ("Staff", "MrAhmed"),
)

# A rule says: IF all premises are true THEN the conclusion is true.
KB_RULES = (
    # --- rules R1-R4 given in the project diagram ---
    {
        "name": "R1",
        "premises": (("Student", "x"), ("Completed", "x", "ProgrammingFundamentals")),
        "conclusion": ("Eligible", "x", "AI"),
        "meaning": "A student who completed Programming Fundamentals is eligible for the AI course.",
    },
    {
        "name": "R2",
        "premises": (("Teaches", "x", "AI"),),
        "conclusion": ("Instructor", "x", "AI"),
        "meaning": "Whoever teaches AI is an instructor of AI.",
    },
    {
        "name": "R3",
        "premises": (("Enrolled", "x", "AI"),),
        "conclusion": ("UsesLab", "x", "Lab1"),
        "meaning": "Anyone enrolled in AI may use Lab1.",
    },
    {
        "name": "R4",
        "premises": (("Instructor", "x", "AI"),),
        "conclusion": ("UsesLab", "x", "Lab1"),
        "meaning": "An instructor of AI may use Lab1.",
    },
    # --- extension rules: who is authorised to book a session (used as the
    #     gatekeeper before the CSP scheduler runs) ---
    {
        "name": "R5",
        "premises": (("UsesLab", "x", "Lab1"),),
        "conclusion": ("CanBook", "x", "Lab1"),
        "meaning": "Anyone allowed to use Lab1 may book a Lab1 session.",
    },
    {
        "name": "R6",
        "premises": (("Staff", "x"),),
        "conclusion": ("CanBook", "x", "Lab1"),
        "meaning": "Staff members may book Lab1 sessions on behalf of groups.",
    },
)

# Things an eligibility question can be about.
KNOWN_COURSES = ("AI", "ProgrammingFundamentals")
KNOWN_LABS = ("Lab1",)

# The resource every booking is authorised against.
BOOKING_RESOURCE = "Lab1"

# ---------------------------------------------------------------------------
# 4. SCHEDULING PROBLEM  (from the "CSP" diagram)
# ---------------------------------------------------------------------------

# Variables: six project groups, each needs one session.
CSP_GROUPS = ("G1", "G2", "G3", "G4", "G5", "G6")

# Domain of every group: the time slot of its session.
CSP_TIME_SLOTS = {
    1: "09:00-10:00",
    2: "10:00-11:00",
    3: "11:00-12:00",
}

# Rooms a session can be held in (both are locations on the campus map, so
# the Search module can later guide the user to the assigned room).
CSP_ROOMS = ("AI_Lab", "Seminar_Room")

# "!=" edges of the diagram: the two groups must NOT share a time slot.
CSP_DIFFERENT_SLOT = (
    ("G1", "G2", "group clash"),
    ("G1", "G4", "group clash"),
    ("G2", "G4", "group clash"),
    ("G3", "G5", "group clash"),
    ("G3", "G6", "group clash"),
    ("G5", "G6", "group clash"),
    ("G1", "G3", "examiner clash"),
    ("G2", "G5", "supervisor clash"),
)

# "<" edge of the diagram: the first group must be scheduled BEFORE the second.
CSP_PRECEDENCE = (
    ("G4", "G3", "precedence"),
)

# ---------------------------------------------------------------------------
# 5. ANN FEATURE ENCODING  (from the Perceptron / MLP diagrams)
# ---------------------------------------------------------------------------

# Fixed input order x1..x7 shown in both network diagrams.
FEATURE_NAMES = (
    "Role",
    "RequestType",
    "Severity",
    "TimeSensitivity",
    "CrowdLevel",
    "Distance",
    "Eligibility",
)

# Every feature is scaled into the range 0..1 before it enters the network.
ROLE_ENCODING = {"Student": 0.0, "Staff": 0.5, "Instructor": 1.0}

REQUEST_TYPE_ENCODING = {
    "Navigation_Only": 0.0,
    "Eligibility_Check": 0.25,
    "Booking_or_Scheduling": 0.5,
    "Full_Service_Request": 0.75,
    "Urgent_Service_Request": 1.0,
}

# Severity, time sensitivity and crowd level are entered on a 1..5 scale.
RATING_MIN = 1
RATING_MAX = 5

# Distance from the service point is entered in campus-map units, 0..10.
DISTANCE_MAX = 10.0
