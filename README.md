# Smart Campus AI Decision Support and Automation System

AL2002 - Artificial Intelligence Lab (Fall 2026) - Semester Capstone Project

One campus "service desk". A user submits a structured request; the system
cleans it, the Request Router picks the right AI pipeline, the modules run,
and one final response is produced.

```
User form -> Input & Preprocessing -> Request Router -> [ANN] -> [Logic/KB] -> [CSP] -> [Search] -> Final Response
```

## 1. How to run (sequence)

Needs only Python 3.8 or newer. No library has to be installed.

| Step | Command | What it does |
|---|---|---|
| 1 | `python main.py` | Opens the interactive menu |
| 2 | `python main.py --demo` | Runs all 15 prepared scenarios and exits |
| 3 | `python main.py --modules` | Shows how each AI module works inside |
| 4 | `python main.py --map` | Opens the visual campus map directly |
| 5 | `python -m unittest test_system -v` | Runs the 29 automated checks |

Inside the menu:

1. **Submit a new request** - fill the structured form (type `cancel` to go back).
2. **Run prepared demo scenarios** - one scenario, or all of them.
3. **Module demonstrations** - Search comparison, Logic trace, CSP heuristics, ANN report.
4. **View campus map, knowledge base and timetable**.
5. **Reset the timetable** - clears the bookings confirmed in this session.
6. **Open the visual campus map** - a window that draws the map and the routes.

After any response that contains a route, the program also asks whether to
show that route on the visual map.

The first run trains the neural networks (a few seconds) and saves them in
`trained_model.json`. Later runs load that file instantly. Delete the file, or
use menu 3 -> 6, to train again.

## 2. Files and modules

| File | Module of the brief | Marks |
|---|---|---|
| `preprocessing.py` | 3.1 Input & Preprocessing | 10 |
| `request_router.py` | 3.2 Request Router | part of integration |
| `ann_priority.py` | 3.3 ANN Priority (Perceptron + MLP) | 20 |
| `logic_kb.py` | 3.4 Logic / Knowledge Base | 20 |
| `csp_scheduler.py` | 3.5 CSP Scheduler | 15 |
| `search_navigation.py` | 3.6 Search & Navigation | 15 |
| `final_response.py` | 3.7 Final Response Layer | 10 (with integration) |
| `campus_system.py` | Request lifecycle (the 5 steps) | integration |
| `campus_data.py` | All predefined data (map, KB, CSP, encodings) | - |
| `main.py` | Menu and request form | - |
| `demo_scenarios.py` | 15 prepared requests | - |
| `module_demos.py` | Demonstrations of each module | - |
| `campus_map_view.py` | Visual campus map window (extra, not required by the brief) | - |
| `test_system.py` | 29 automated tests | code quality |

## 3. Request types and their pipelines

| Request type | Pipeline |
|---|---|
| Navigation_Only | Search |
| Eligibility_Check | Logic/KB |
| Booking_or_Scheduling | Logic/KB -> CSP (-> Search if a route is asked for) |
| Urgent_Service_Request | ANN -> Logic/KB -> CSP (-> Search if a route is asked for) |
| Full_Service_Request | ANN -> Logic/KB -> CSP -> Search |

Rules the system enforces:

- The ANN predicts **priority only**. It never approves or rejects.
- Logic/KB is the **gatekeeper**. If it rejects, the pipeline stops and the
  reason is explained. CSP and Search are skipped.
- CSP never runs before logical validation.

## 4. What each module does

### Input & Preprocessing
Validates required fields and value ranges, normalises spelling
(`"ai lab"` -> `AI_Lab`, `"dr. khan"` -> `DrKhan`), detects the request type
when it is left empty, builds the standard request object and the 7-number ANN
feature vector. A bad form is refused with **every** problem listed.

### Request Router
A routing table maps the request type to an ordered list of modules, runs them,
and stops the pipeline when a module says stop.

### ANN Priority
- Inputs x1..x7: Role, RequestType, Severity, TimeSensitivity, CrowdLevel,
  Distance, Eligibility (all scaled to 0..1).
- **Perceptron**: one neuron, step activation, binary "Urgent?" baseline.
- **MLP 7-4-3-4**: tanh hidden layers, softmax output, back-propagation with
  stochastic gradient descent. Classes: Low, Normal, High, Urgent.
- Written in plain Python, so every step of the maths is visible.
- The brief gives no dataset, so 1000 labelled examples are generated from a
  documented scoring rule plus noise (800 train / 200 test).
- Results: Perceptron 97.5% test accuracy (binary), MLP 91.5% (4 classes).

### Logic / Knowledge Base
- Facts and rules R1-R4 exactly as in the project diagram.
- Extensions (marked in `campus_data.py`): fact `Staff(MrAhmed)`, rule R5
  `UsesLab(x, Lab1) => CanBook(x, Lab1)`, rule R6 `Staff(x) => CanBook(x, Lab1)`.
- **Forward chaining** derives all facts and records the proof.
- **Backward chaining** proves the same query independently (self-check).
- A rejected query is explained: which rule could prove it and which fact is
  missing.
- The role typed in the form is itself verified against the knowledge base.

### CSP Scheduler
- Variables G1..G6, domain Slot 1-3, constraints exactly as in the diagram
  (six `!=`, examiner clash G1!=G3, supervisor clash G2!=G5, precedence G4<G3).
- Stage 1 assigns time slots; stage 2 assigns rooms (AI_Lab, Seminar_Room) so
  that two sessions in the same slot never share a room.
- Backtracking with **MRV, Degree heuristic, LCV and Forward Checking**.
  Plain backtracking needs 4 backtracks; the full solver needs 0.
- The ANN priority only chooses which feasible slot is preferred
  (Urgent = earliest). It can never break a constraint.
- Confirmed bookings are remembered during the session, so later requests are
  scheduled around them.

### Search & Navigation
- 13 locations, 19 weighted paths, coordinates as in the diagram.
- Policy: **BFS** for unweighted routes, **A\*** for weighted routes, **UCS**
  as the fallback when no suitable heuristic exists.
- Important finding: plain straight-line distance is **not admissible** on
  this map (Main_Gate to Bus_Stop is 3 units apart but the path costs 1). The
  heuristic is therefore scaled by 1/3 (the smallest cost/length ratio of any
  edge), which makes it consistent, so A\* stays optimal. A heuristic that
  fails the consistency check makes the policy fall back to UCS.
- Also implemented for comparison: DFS, DLS, IDS, Greedy, Bidirectional BFS, RBFS.

### Final Response Layer
Combines the outputs of the modules that actually ran into one answer:
priority, eligibility/authorisation with proof, assignment, route, and a
plain-language final answer.

### Visual campus map (extra)
An optional window (`campus_map_view.py`, built with tkinter, which ships
with Python). It adds no new intelligence: every route comes from
`search_navigation.py`, and the window only draws the result.

- Draws the 13 locations at the diagram's coordinates and the 19 paths with costs.
- Click two places, or choose them from the lists, to get a route.
- **Find route** shows the route and numbers every place in the order the
  algorithm explored it.
- **Animate search** replays that exploration step by step.
- **Compare all** runs every algorithm on the same route.
- The algorithm list offers the system policy (shortest distance / fewest
  stops) or any single algorithm: BFS, DFS, IDS, Bidirectional BFS, UCS,
  Greedy, A\*, RBFS.
- Rooms that hold confirmed bookings from the CSP scheduler are ringed.
- The map data is not changed: locations, paths and costs are the brief's.
- The console program works without it, for example on a computer that
  cannot open windows.

## 5. Users known to the knowledge base

| User | Role | Can do |
|---|---|---|
| Ali | Student | Eligible for AI, uses Lab1, can book |
| Sara | Student | Not eligible, cannot use Lab1, booking is rejected |
| DrKhan | Instructor | Uses Lab1, can book |
| MrAhmed | Staff | Can book |

Any other name is refused by the rule check, because nothing is known about
that person.

## 6. Project report

The folder `Report/` holds the project report as a Word file and as a PDF
(same content): overview, modules completed, sequence to run, AI concepts
with code snippets, output of every task, testing, and the complete source
code in the appendix.

## 7. Quick examples to try in the menu

- Navigation: Ali, Student, from `main gate` to `ai lab`.
- Eligibility: Sara, Student, Course_Eligibility -> answer NO with the reason.
- Booking: Ali, group G3, preferred slot 1 -> slot 1 refused (G4 must come first).
- Rejection: Sara, Booking for G2 -> stopped at Logic/KB.
- Full service: Ali, G1, ratings 4/3/3/5/yes, from Main_Gate.
- Invalid input: role `Visitor`, severity `9` -> refused with the list of problems.
