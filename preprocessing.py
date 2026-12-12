"""
preprocessing.py
================
MODULE 1 - INPUT & PREPROCESSING

This is the first stage of the Smart Campus pipeline. It receives the raw
structured form filled by the user and turns it into one clean, standard
request object that every other module can trust.

What this module does (in order):
    1. validate fields   - required fields present, values inside legal ranges
    2. normalise values  - "ai lab" -> "AI_Lab", "student " -> "Student"
    3. detect request type (when the form did not state it)
    4. build the standard request object (CampusRequest)
    5. prepare module inputs - the 7-number ANN feature vector, when needed

This module never decides anything about the request. It only cleans it.
If the form is wrong it raises ValidationError listing EVERY problem found,
so the system rejects bad input instead of crashing.
"""

import math
import re
from dataclasses import dataclass, field
from typing import List, Optional

import campus_data as data

# The five numeric fields that feed the ANN.
ANN_FIELDS = ("severity", "time_sensitivity", "crowd_level", "distance", "eligibility_flag")

# Fields each request type actually uses (anything else is ignored with a note).
FIELDS_USED = {
    "Navigation_Only": ("source", "destination", "route_mode"),
    "Eligibility_Check": ("check_type", "target"),
    "Booking_or_Scheduling": ("group_id", "preferred_slot", "need_route", "source"),
    "Urgent_Service_Request": ("group_id", "preferred_slot", "need_route", "source") + ANN_FIELDS,
    "Full_Service_Request": ("group_id", "preferred_slot", "need_route", "source") + ANN_FIELDS,
}

# Fields that MUST be filled for each request type.
REQUIRED_FIELDS = {
    "Navigation_Only": ("source", "destination"),
    "Eligibility_Check": ("check_type",),
    "Booking_or_Scheduling": ("group_id",),
    "Urgent_Service_Request": ("group_id",) + ANN_FIELDS,
    "Full_Service_Request": ("group_id", "source") + ANN_FIELDS,
}

# Request types whose pipeline contains the ANN priority module.
ANN_REQUEST_TYPES = ("Urgent_Service_Request", "Full_Service_Request")

# Extra words accepted for the route mode.
ROUTE_MODE_ALIASES = {
    "weighted": "Shortest_Distance",
    "shortest": "Shortest_Distance",
    "unweighted": "Fewest_Stops",
    "hops": "Fewest_Stops",
}

# Counter used to give every accepted request a unique id (REQ-0001, ...).
_request_counter = 0


class ValidationError(Exception):
    """Raised when a request form cannot be accepted by the system."""

    def __init__(self, problems):
        """
        Store every problem found in the form.
        A single message is accepted too and is wrapped into a list.
        """
        if isinstance(problems, str):
            problems = [problems]
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


@dataclass
class CampusRequest:
    """The standard request object passed from preprocessing to the router."""

    request_id: str
    user_name: str
    role: str
    request_type: str
    source: Optional[str] = None
    destination: Optional[str] = None
    route_mode: Optional[str] = None
    check_type: Optional[str] = None
    target: Optional[str] = None
    group_id: Optional[str] = None
    preferred_slot: Optional[int] = None
    need_route: bool = False
    severity: Optional[int] = None
    time_sensitivity: Optional[int] = None
    crowd_level: Optional[int] = None
    distance: Optional[float] = None
    eligibility_flag: Optional[int] = None
    feature_vector: Optional[List[float]] = None
    notes: List[str] = field(default_factory=list)

    def filled_fields(self):
        """
        Return (field name, value) pairs for the fields that carry a value,
        used when the request object is printed for the user.
        """
        hidden = ("request_id", "user_name", "role", "request_type", "feature_vector", "notes")
        pairs = []
        for name, value in self.__dict__.items():
            if name in hidden or value is None:
                continue
            if name == "need_route" and self.request_type == "Navigation_Only":
                continue
            if name == "need_route" and self.request_type == "Eligibility_Check":
                continue
            pairs.append((name, value))
        return pairs


def next_request_id():
    """Create the next unique request id, for example 'REQ-0007'."""
    global _request_counter
    _request_counter += 1
    return "REQ-{:04d}".format(_request_counter)


def canonical_key(text):
    """
    Reduce any text to lowercase letters and digits only, so that
    'AI Lab', 'ai_lab' and 'Ai-Lab' all become the same key 'ailab'.
    """
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def is_blank(value):
    """Tell whether a form field was left empty (None, '' or only spaces)."""
    return value is None or str(value).strip() == ""


def match_option(value, options, field_name, aliases=None):
    """
    Normalise a typed value to one of the allowed options.

    Accepted input, in this order:
        - the menu number of the option ("2" -> second option)
        - the option itself in any letter case / spacing ("ai lab")
        - a known alias ("lab1" -> "AI_Lab")
        - a part of exactly one option ("medical" -> "Medical_Center")
    Raises ValueError with a helpful message when nothing matches or when
    the text matches more than one option.
    """
    text = str(value).strip()
    key = canonical_key(text)
    if not key:
        raise ValueError("{} is required.".format(field_name))

    if text.isdigit() and 1 <= int(text) <= len(options):
        return options[int(text) - 1]

    option_keys = {canonical_key(option): option for option in options}
    if key in option_keys:
        return option_keys[key]
    if aliases and key in aliases:
        return aliases[key]

    partial_matches = [option for option_key, option in option_keys.items() if key in option_key]
    if len(partial_matches) == 1:
        return partial_matches[0]
    if len(partial_matches) > 1:
        raise ValueError("{} '{}' is ambiguous. It matches: {}.".format(
            field_name, text, ", ".join(partial_matches)))
    raise ValueError("{} '{}' is not recognised. Valid options: {}.".format(
        field_name, text, ", ".join(options)))


def parse_whole_number(value, low, high, field_name):
    """
    Convert a typed value to a whole number and check it lies in [low, high].
    Text, decimals and out-of-range numbers raise ValueError.
    """
    text = str(value).strip()
    try:
        number = int(text)
    except ValueError:
        raise ValueError("{} must be a whole number from {} to {} (got '{}').".format(
            field_name, low, high, text))
    if number < low or number > high:
        raise ValueError("{} must be from {} to {} (got {}).".format(field_name, low, high, number))
    return number


def parse_decimal_number(value, low, high, field_name):
    """
    Convert a typed value to a decimal number and check it lies in [low, high].
    Text, 'nan', 'inf' and out-of-range numbers raise ValueError.
    """
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        raise ValueError("{} must be a number from {} to {} (got '{}').".format(
            field_name, low, high, text))
    if math.isnan(number) or math.isinf(number):
        raise ValueError("{} must be a real number (got '{}').".format(field_name, text))
    if number < low or number > high:
        raise ValueError("{} must be from {} to {} (got {}).".format(field_name, low, high, number))
    return round(number, 2)


def parse_yes_no(value, field_name):
    """Convert yes/no style answers (yes, y, true, 1, no, n, false, 0) to True/False."""
    key = canonical_key(value)
    if key in ("yes", "y", "true", "1"):
        return True
    if key in ("no", "n", "false", "0"):
        return False
    raise ValueError("{} must be yes or no (got '{}').".format(field_name, str(value).strip()))


def normalize_user_name(value):
    """
    Clean a typed user name.
    Known campus users are mapped to their knowledge-base spelling
    ('dr. khan' -> 'DrKhan'); unknown names are capitalised ('bilal' -> 'Bilal').
    """
    if is_blank(value):
        raise ValueError("user_name is required.")
    text = str(value).strip()
    if not re.fullmatch(r"[A-Za-z][A-Za-z .'_-]*", text):
        raise ValueError("user_name '{}' is not valid. Use letters only.".format(text))
    key = canonical_key(text)
    for known_user in data.KNOWN_USERS:
        if canonical_key(known_user) == key:
            return known_user
    parts = [part for part in re.split(r"[ ._'-]+", text) if part]
    return "".join(part[0].upper() + part[1:] for part in parts)


def detect_request_type(raw):
    """
    Work out the request type from the fields that were filled, used when the
    form did not state a request type.

        ANN ratings + group + source -> Full_Service_Request
        ANN ratings + group          -> Urgent_Service_Request
        group only                   -> Booking_or_Scheduling
        check_type                   -> Eligibility_Check
        source + destination         -> Navigation_Only
    """
    has_ratings = not is_blank(raw.get("severity")) or not is_blank(raw.get("time_sensitivity"))
    has_group = not is_blank(raw.get("group_id"))
    has_source = not is_blank(raw.get("source"))
    if has_ratings and has_group:
        return "Full_Service_Request" if has_source else "Urgent_Service_Request"
    if has_group:
        return "Booking_or_Scheduling"
    if not is_blank(raw.get("check_type")):
        return "Eligibility_Check"
    if has_source and not is_blank(raw.get("destination")):
        return "Navigation_Only"
    raise ValueError("request_type is missing and could not be detected from the other fields.")


def encode_features(role, request_type, severity, time_sensitivity, crowd_level, distance,
                    eligibility_flag):
    """
    Build the ANN feature vector in the fixed order of the network diagrams:
        x1 Role, x2 RequestType, x3 Severity, x4 TimeSensitivity,
        x5 CrowdLevel, x6 Distance, x7 Eligibility
    Every value is scaled into 0..1 so no feature dominates the others.
    """
    rating_span = float(data.RATING_MAX - data.RATING_MIN)
    return [
        data.ROLE_ENCODING[role],
        data.REQUEST_TYPE_ENCODING[request_type],
        round((severity - data.RATING_MIN) / rating_span, 4),
        round((time_sensitivity - data.RATING_MIN) / rating_span, 4),
        round((crowd_level - data.RATING_MIN) / rating_span, 4),
        round(min(max(distance, 0.0), data.DISTANCE_MAX) / data.DISTANCE_MAX, 4),
        float(eligibility_flag),
    ]


def _collect(problems, validator, *arguments):
    """
    Run one field validator. If it fails, remember the error message in
    'problems' and return None, so the remaining fields are still checked
    and the user sees every mistake at once.
    """
    try:
        return validator(*arguments)
    except ValueError as error:
        problems.append(str(error))
        return None


def _note_change(notes, field_name, typed_value, clean_value):
    """Record a note when normalisation changed what the user typed."""
    if clean_value is not None and str(typed_value).strip() != str(clean_value):
        notes.append("{}: '{}' normalised to '{}'".format(
            field_name, str(typed_value).strip(), clean_value))


def _default_target(check_type):
    """Return the default subject of an eligibility question (AI course or Lab1)."""
    if check_type == "Course_Eligibility":
        return data.KNOWN_COURSES[0]
    return data.KNOWN_LABS[0]


def _parse_type_fields(raw, request_type, values, problems, notes):
    """
    Validate and normalise every field that the given request type uses.
    Clean values are written into the 'values' dictionary; errors go to
    'problems'; normalisation remarks go to 'notes'.
    """
    locations = tuple(data.CAMPUS_COORDINATES)
    used = FIELDS_USED[request_type]

    for name in ("source", "destination"):
        if name in used and not is_blank(raw.get(name)):
            values[name] = _collect(problems, match_option, raw[name], locations, name,
                                    data.LOCATION_ALIASES)
            _note_change(notes, name, raw[name], values[name])

    if "route_mode" in used:
        if is_blank(raw.get("route_mode")):
            values["route_mode"] = data.ROUTE_MODES[0]
            notes.append("route_mode not given, default '{}' used".format(data.ROUTE_MODES[0]))
        else:
            values["route_mode"] = _collect(problems, match_option, raw["route_mode"],
                                            data.ROUTE_MODES, "route_mode", ROUTE_MODE_ALIASES)
            _note_change(notes, "route_mode", raw["route_mode"], values["route_mode"])

    if "check_type" in used and not is_blank(raw.get("check_type")):
        values["check_type"] = _collect(problems, match_option, raw["check_type"],
                                        data.CHECK_TYPES, "check_type")
        _note_change(notes, "check_type", raw["check_type"], values["check_type"])
        if values["check_type"] is not None:
            allowed = data.KNOWN_COURSES if values["check_type"] == "Course_Eligibility" \
                else data.KNOWN_LABS
            if is_blank(raw.get("target")):
                values["target"] = _default_target(values["check_type"])
                notes.append("target not given, default '{}' used".format(values["target"]))
            else:
                values["target"] = _collect(problems, match_option, raw["target"], allowed,
                                            "target")
                _note_change(notes, "target", raw["target"], values["target"])

    if "group_id" in used and not is_blank(raw.get("group_id")):
        values["group_id"] = _collect(problems, match_option, raw["group_id"],
                                      data.CSP_GROUPS, "group_id")
        _note_change(notes, "group_id", raw["group_id"], values["group_id"])

    if "preferred_slot" in used and not is_blank(raw.get("preferred_slot")):
        if canonical_key(raw["preferred_slot"]) not in ("none", "any", "no"):
            slots = sorted(data.CSP_TIME_SLOTS)
            values["preferred_slot"] = _collect(problems, parse_whole_number,
                                                raw["preferred_slot"], slots[0], slots[-1],
                                                "preferred_slot")

    if "need_route" in used:
        if request_type == "Full_Service_Request":
            values["need_route"] = True
        elif not is_blank(raw.get("need_route")):
            values["need_route"] = _collect(problems, parse_yes_no, raw["need_route"],
                                            "need_route")
        if values.get("need_route") and is_blank(raw.get("source")):
            problems.append("source is required when route guidance is requested.")

    for name in ("severity", "time_sensitivity", "crowd_level"):
        if name in used and not is_blank(raw.get(name)):
            values[name] = _collect(problems, parse_whole_number, raw[name],
                                    data.RATING_MIN, data.RATING_MAX, name)
    if "distance" in used and not is_blank(raw.get("distance")):
        values["distance"] = _collect(problems, parse_decimal_number, raw["distance"],
                                      0.0, data.DISTANCE_MAX, "distance")
    if "eligibility_flag" in used and not is_blank(raw.get("eligibility_flag")):
        flag = _collect(problems, parse_yes_no, raw["eligibility_flag"], "eligibility_flag")
        values["eligibility_flag"] = None if flag is None else int(flag)


def preprocess_request(raw_request):
    """
    Turn a raw structured form (dictionary of typed answers) into a clean
    CampusRequest object.

    Steps: validate common fields -> find the request type -> check required
    fields -> normalise every used field -> build the ANN feature vector.
    Raises ValidationError (with the full list of problems) for a bad form.
    """
    if not isinstance(raw_request, dict):
        raise ValidationError("The request must be a structured form (a dictionary of fields).")

    raw = {str(key).strip().lower(): value for key, value in raw_request.items()}
    problems = []
    notes = []

    # --- fields every request must carry --------------------------------
    user_name = _collect(problems, normalize_user_name, raw.get("user_name"))
    _note_change(notes, "user_name", raw.get("user_name", ""), user_name)

    role = None
    if is_blank(raw.get("role")):
        problems.append("role is required. Valid options: {}.".format(", ".join(data.ROLES)))
    else:
        role = _collect(problems, match_option, raw["role"], data.ROLES, "role")
        _note_change(notes, "role", raw["role"], role)

    # --- request type: stated in the form, otherwise detected -----------
    if is_blank(raw.get("request_type")):
        request_type = _collect(problems, detect_request_type, raw)
        if request_type is not None:
            notes.append("request_type not given, detected as '{}'".format(request_type))
    else:
        request_type = _collect(problems, match_option, raw["request_type"],
                                data.REQUEST_TYPES, "request_type")
        _note_change(notes, "request_type", raw["request_type"], request_type)

    if request_type is None:
        raise ValidationError(problems)

    # --- required fields of this request type ---------------------------
    for name in REQUIRED_FIELDS[request_type]:
        if is_blank(raw.get(name)):
            problems.append("Missing required field '{}' for {}.".format(name, request_type))

    # --- fields that do not belong to this request type are ignored -----
    known_fields = set(("user_name", "role", "request_type"))
    for type_fields in FIELDS_USED.values():
        known_fields.update(type_fields)
    for name in sorted(raw):
        if is_blank(raw[name]):
            continue
        if name not in known_fields:
            notes.append("unknown field '{}' ignored".format(name))
        elif name not in FIELDS_USED[request_type] and name not in ("user_name", "role",
                                                                    "request_type"):
            notes.append("field '{}' is not used by {} and was ignored".format(name, request_type))

    # --- validate and normalise the fields this request type uses -------
    values = {}
    _parse_type_fields(raw, request_type, values, problems, notes)

    if problems:
        raise ValidationError(problems)

    request = CampusRequest(
        request_id=next_request_id(),
        user_name=user_name,
        role=role,
        request_type=request_type,
        source=values.get("source"),
        destination=values.get("destination"),
        route_mode=values.get("route_mode"),
        check_type=values.get("check_type"),
        target=values.get("target"),
        group_id=values.get("group_id"),
        preferred_slot=values.get("preferred_slot"),
        need_route=bool(values.get("need_route", False)),
        severity=values.get("severity"),
        time_sensitivity=values.get("time_sensitivity"),
        crowd_level=values.get("crowd_level"),
        distance=values.get("distance"),
        eligibility_flag=values.get("eligibility_flag"),
        notes=notes,
    )

    # --- prepare the ANN input only when the pipeline will use the ANN --
    if request_type in ANN_REQUEST_TYPES:
        request.feature_vector = encode_features(
            request.role, request.request_type, request.severity, request.time_sensitivity,
            request.crowd_level, request.distance, request.eligibility_flag)

    return request
