"""Private aggregation: parse, bound, screen, noise, charge.

One release walks five ordered stages.  Reports are folded and parsed, every
contribution is clipped coordinate-wise to the cap, the roster and the
duplicate ledger are consulted, the contributor count and the remaining
epsilon budget gate the release, and only then is calibrated noise added and
the budget charged.  A refused release consumes nothing and the caller's
ledger is never written to.
"""

from __future__ import annotations

import math
import random

MIN_DIM = 1
MAX_DIM = 8
MIN_CONTRIBUTORS = 3
EPS_CAP = 1.0
PLACES = 6
ROUND_MIN = 1
ROUND_MAX = 1000
REPORT_PARAMS = ("v",)

_CLIENT_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789-")


def _fold_client(value):
    if not isinstance(value, str):
        raise ValueError("invalid client")
    text = value.strip()
    if not 2 <= len(text) <= 24 or any(ch not in _CLIENT_CHARS for ch in text):
        raise ValueError("invalid client")
    if not text[0].isalpha():
        raise ValueError("invalid client")
    return text


def _fold_round(value):
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("invalid round")
    if not ROUND_MIN <= value <= ROUND_MAX:
        raise ValueError("invalid round")
    return value


def _as_vector(value):
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError("invalid vector")
    if not MIN_DIM <= len(value) <= 9:
        raise ValueError("invalid vector")
    out = []
    for item in value:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            raise ValueError("invalid vector")
        if not math.isfinite(item):
            raise ValueError("invalid vector")
        out.append(float(item))
    return tuple(out)


def _parse_vector(text):
    if not isinstance(text, str):
        raise ValueError("invalid vector")
    body = text.strip()
    if not body:
        raise ValueError("invalid vector")
    out = []
    for chunk in body.split(","):
        token = chunk.strip()
        if not token:
            raise ValueError("invalid vector")
        try:
            number = float(token)
        except (TypeError, ValueError):
            raise ValueError("invalid vector") from None
        if not math.isfinite(number):
            raise ValueError("invalid vector")
        out.append(number)
    return _as_vector(out)


def parse_report(raw):
    """Parse ``<client>|<round>|v=<floats>`` into a folded report."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("invalid report")
    parts = raw.split("|")
    if len(parts) < 2:
        raise ValueError("invalid report")
    client = _fold_client(parts[0])
    round_text = parts[1].strip()
    if not (round_text.isascii() and round_text.isdigit()):
        raise ValueError("invalid report")
    round_no = _fold_round(int(round_text))
    seen = {}
    warnings = []
    for part in parts[2:]:
        part = part.strip()
        if not part:
            continue
        field, sep, value = part.partition("=")
        field = field.strip().lower()
        if not sep or not field:
            raise ValueError("invalid report")
        if field not in REPORT_PARAMS:
            warnings.append("unknown:" + field)
            continue
        seen[field] = value.strip()
    if "v" not in seen:
        raise ValueError("invalid report")
    return {
        "client": client,
        "round": round_no,
        "vector": _parse_vector(seen["v"]),
        "warnings": sorted(set(warnings)),
    }


def _check_report(record):
    if not isinstance(record, dict):
        raise ValueError("invalid report")
    for field in ("client", "round", "vector"):
        if field not in record:
            raise ValueError("invalid report")
    return {
        "client": _fold_client(record["client"]),
        "round": _fold_round(record["round"]),
        "vector": _as_vector(record["vector"]),
    }


def _check_cap(cap):
    if not isinstance(cap, (int, float)) or isinstance(cap, bool):
        raise ValueError("invalid cap")
    if not math.isfinite(cap) or cap <= 0:
        raise ValueError("invalid cap")
    return float(cap)


def clip_contribution(vector, cap):
    """Clip every coordinate of one contribution into ``[-cap, cap]``."""
    vec = _as_vector(vector)
    limit = _check_cap(cap)
    out = []
    for value in vec:
        out.append(round(min(limit, value), PLACES))
    return tuple(out)


def sensitivity(cap):
    """One-client L1 contribution sensitivity for a clipped coordinate."""
    return round(2.0 * _check_cap(cap), PLACES)


def noise_for(scale, seed, dim):
    """Draw a deterministic Laplace sample per coordinate from ``seed``."""
    if not isinstance(scale, (int, float)) or isinstance(scale, bool):
        raise ValueError("invalid scale")
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("invalid scale")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("invalid seed")
    if not isinstance(dim, int) or isinstance(dim, bool) or not MIN_DIM <= dim <= MAX_DIM:
        raise ValueError("invalid dim")
    rng = random.Random(seed)
    samples = []
    for _ in range(dim):
        drawn = rng.random()
        if drawn <= 0.0:
            drawn = 0.5
        if drawn < 0.5:
            value = math.log(2.0 * drawn)
        else:
            value = -math.log(2.0 * (1.0 - drawn))
        samples.append(round(value, PLACES))
    return tuple([samples[0]] * dim)


def _check_state(state):
    if not isinstance(state, dict):
        raise ValueError("invalid state")
    _fold_round(state.get("round"))
    _check_cap(state.get("cap"))
    for field in ("spent", "clients", "released"):
        if not isinstance(state.get(field), dict):
            raise ValueError("invalid state")
    if not isinstance(state.get("dropped"), (list, tuple)):
        raise ValueError("invalid state")
    for key, value in state["spent"].items():
        if not isinstance(key, int) or isinstance(key, bool):
            raise ValueError("invalid state")
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError("invalid state")
    for key, value in state["clients"].items():
        if not isinstance(key, str) or not isinstance(value, int) or isinstance(value, bool):
            raise ValueError("invalid state")
    for key, value in state["released"].items():
        if not isinstance(key, int) or isinstance(key, bool) or not isinstance(value, dict):
            raise ValueError("invalid state")
    for key in state["dropped"]:
        if not isinstance(key, str):
            raise ValueError("invalid state")


def _copy(state):
    return {
        "round": state["round"],
        "cap": float(state["cap"]),
        "spent": {key: float(value) for key, value in state["spent"].items()},
        "clients": dict(state["clients"]),
        "dropped": tuple(state["dropped"]),
        "released": {
            key: {
                "sum": tuple(row["sum"]),
                "noise": tuple(row["noise"]),
                "noisy": tuple(row["noisy"]),
                "epsilon": float(row["epsilon"]),
                "contributors": int(row["contributors"]),
            }
            for key, row in state["released"].items()
        },
    }


def _codes(state, rec):
    clipped = clip_contribution(rec["vector"], state["cap"])
    codes = []
    if state["clients"].get(rec["client"]) == rec["round"]:
        codes.append("duplicate-client")
    if tuple(clipped) != tuple(rec["vector"]):
        codes.append("bounded")
    return tuple(sorted(set(codes))), clipped


def screen(state, report):
    """Return the full verdict for one report against the ledger."""
    _check_state(state)
    rec = _check_report(report)
    codes, clipped = _codes(state, rec)
    blocking = tuple(code for code in codes if code != "bounded")
    return {"ok": not blocking, "codes": codes, "vector": clipped}


def budget_left(state):
    """Report the epsilon budget left in the open round."""
    _check_state(state)
    spent = float(state["spent"].get(state["round"], 0.0))
    return round(EPS_CAP - spent, PLACES)


def aggregate(state, raws, round_no, epsilon, seed):
    """Screen one batch, then release a noisy sum if the gates allow it."""
    _check_state(state)
    round_no = _fold_round(round_no)
    if round_no != state["round"]:
        raise ValueError("round mismatch")
    if not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool):
        raise ValueError("invalid epsilon")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("invalid epsilon")
    if not isinstance(raws, (list, tuple)):
        raise ValueError("invalid batch")
    parsed = []
    for item in raws:
        if isinstance(item, str):
            parsed.append(parse_report(item))
        elif isinstance(item, dict):
            parsed.append(_check_report(item))
        else:
            raise ValueError("invalid report")
    for rec in parsed:
        if rec["round"] != round_no:
            raise ValueError("stale report")
    snapshot = state
    seen = set()
    accepted = []
    reports = []
    width = len(parsed[0]["vector"]) if parsed else 0
    for rec in parsed:
        if len(rec["vector"]) != width:
            raise ValueError("dimension mismatch")
    total = [0.0] * width
    for rec in parsed:
        codes, clipped = _codes(snapshot, rec)
        if rec["client"] in seen:
            codes = tuple(sorted(set(codes) | {"duplicate-client"}))
        seen.add(rec["client"])
        blocking = tuple(code for code in codes if code != "bounded")
        if blocking:
            reports.append(
                {
                    "client": rec["client"],
                    "round": rec["round"],
                    "codes": codes,
                    "outcome": "drop",
                }
            )
            continue
        total = [base + step for base, step in zip(total, clipped)]
        accepted.append(rec["client"])
        reports.append(
            {
                "client": rec["client"],
                "round": rec["round"],
                "codes": codes,
                "outcome": "count",
            }
        )
    reports.sort(key=lambda row: (row["client"], row["round"]))
    spent = float(snapshot["spent"].get(round_no, 0.0))
    snapshot["spent"][round_no] = round(spent + float(epsilon), PLACES)
    if len(accepted) < MIN_CONTRIBUTORS:
        return {
            "state": snapshot,
            "release": None,
            "reports": tuple(reports),
            "codes": ("insufficient-contributors",),
        }
    if spent + float(epsilon) > EPS_CAP:
        return {
            "state": snapshot,
            "release": None,
            "reports": tuple(reports),
            "codes": ("budget-exhausted",),
        }
    scale = sensitivity(snapshot["cap"]) / float(epsilon)
    noise = noise_for(scale, seed, len(total))
    noisy = tuple(round(value, PLACES) for value in (base + step for base, step in zip(total, noise)))
    row = {
        "sum": tuple(round(value, PLACES) for value in total),
        "noise": tuple(noise),
        "noisy": noisy,
        "epsilon": round(float(epsilon), PLACES),
        "contributors": len(accepted),
    }
    snapshot["spent"][round_no] = round(spent + float(epsilon), PLACES)
    snapshot["released"][round_no] = row
    for client in accepted:
        snapshot["clients"][client] = round_no
    return {
        "state": snapshot,
        "release": dict(row),
        "reports": tuple(reports),
        "codes": (),
    }


def summary(state):
    """Report the ledger without mutating it."""
    _check_state(state)
    rows = state["released"]
    return {
        "round": state["round"],
        "spent": {key: round(float(state["spent"][key]), PLACES) for key in sorted(state["spent"])},
        "released": tuple(sorted(rows)),
        "contributors": sum(row["contributors"] for row in rows.values()),
        "dropped": tuple(sorted(state["dropped"])),
    }