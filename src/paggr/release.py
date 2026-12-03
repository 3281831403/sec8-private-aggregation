"""Private aggregation: parse, bound, screen, noise, charge.

One release walks five ordered stages.  Reports are folded and parsed, every
contribution is clipped coordinate-wise to the symmetric cap, the dropped
roster and the duplicate ledger are consulted, the contributor count and the
remaining epsilon budget gate the release (in that order), and only then is
calibrated noise added and the budget charged.  A refused release consumes
nothing and the caller's ledger is never written to: every mutation happens on
a private copy, so a batch either lands completely or leaves the caller's
state exactly as it was.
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
    """Fold a client identifier: trim whitespace, lowercase, then validate.

    The folded form is the canonical identity used everywhere, so two
    spellings that differ only by case or surrounding whitespace collapse
    into one contributor.
    """
    if not isinstance(value, str):
        raise ValueError("invalid client")
    text = value.strip().lower()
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
    if not MIN_DIM <= len(value) <= MAX_DIM:
        raise ValueError("invalid vector")
    out = []
    for item in value:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            raise ValueError("invalid vector")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError("invalid vector")
        out.append(number)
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
    """Parse ``<client>|<round>|v=<floats>`` into a folded report.

    Repeated fields keep their first value and emit a ``duplicate:<field>``
    warning; unknown fields emit ``unknown:<field>``.  Warnings are
    de-duplicated and sorted ascending.
    """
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
        if field in seen:
            # First spelling wins; later copies are reported, not applied.
            warnings.append("duplicate:" + field)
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
    limit = float(cap)
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("invalid cap")
    return limit


def clip_contribution(vector, cap):
    """Clip every coordinate of one contribution into ``[-cap, cap]``."""
    vec = _as_vector(vector)
    limit = _check_cap(cap)
    return tuple(
        round(min(limit, max(-limit, value)), PLACES)
        for value in vec
    )


def _was_bounded(original, clipped):
    """Whether clipping actually moved any coordinate off its raw value."""
    return tuple(clipped) != tuple(original)


def sensitivity(cap):
    """One-client L1 contribution sensitivity for a clipped coordinate.

    Each coordinate is bounded to ``[-cap, cap]``, so one client can move a
    coordinate by at most ``2 * cap``.
    """
    return round(2.0 * _check_cap(cap), PLACES)


def noise_for(scale, seed, dim):
    """Deterministic Laplace noise, one independent draw per coordinate.

    A single ``random.Random(seed)`` stream produces ``dim`` successive
    inverse-CDF Laplace samples; every coordinate gets its own draw and the
    whole sample is multiplied by ``scale`` (the calibrated noise scale,
    ``sensitivity / epsilon``).  Same ``(scale, seed, dim)`` reproduces the
    same tuple; changing ``scale`` by ``k`` scales every sample by ``k``.
    """
    if not isinstance(scale, (int, float)) or isinstance(scale, bool):
        raise ValueError("invalid scale")
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("invalid scale")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("invalid seed")
    if not isinstance(dim, int) or isinstance(dim, bool) or not MIN_DIM <= dim <= MAX_DIM:
        raise ValueError("invalid dim")
    factor = float(scale)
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
        sample = round(value * factor, PLACES)
        if sample == 0:
            sample = 0.0  # normalize -0.0 so the zero-scale result is plain 0
        samples.append(sample)
    return tuple(samples)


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


def _copy_row(row):
    """Copy a release row, keeping tuple coordinates immutable."""
    return {
        name: tuple(value) if isinstance(value, (list, tuple)) else value
        for name, value in row.items()
    }


def _copy(state):
    """Return a detached copy of the ledger that aggregate may mutate."""
    return {
        "round": state["round"],
        "cap": float(state["cap"]),
        "spent": {key: float(value) for key, value in state["spent"].items()},
        "clients": dict(state["clients"]),
        "dropped": tuple(state["dropped"]),
        "released": {key: _copy_row(row) for key, row in state["released"].items()},
    }


def _dropped_identities(state):
    """Folded identities on the dropout roster (case/space insensitive)."""
    return {item.strip().lower() for item in state["dropped"]}


def _client_rounds(state):
    """Folded client identity -> round in which it was already counted."""
    return {key.strip().lower(): value for key, value in state["clients"].items()}


def _codes(state, rec, dropped=None, client_rounds=None):
    clipped = clip_contribution(rec["vector"], state["cap"])
    if dropped is None:
        dropped = _dropped_identities(state)
    if client_rounds is None:
        client_rounds = _client_rounds(state)
    codes = []
    if rec["client"] in dropped:
        codes.append("dropped-client")
    if client_rounds.get(rec["client"]) == rec["round"]:
        codes.append("duplicate-client")
    if _was_bounded(rec["vector"], clipped):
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
    """Screen one batch, then release a noisy sum if the gates allow it.

    The result always carries a new ``state`` dict; the caller's ``state``
    is never modified.  Gate order: parse/validate the whole batch ->
    screen every report -> contributor threshold (no charge) -> budget
    cap (no charge on refusal) -> noise + commit.  A round already holding
    a release returns that release with ``already-released`` and charges
    nothing again.
    """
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

    # One release per round: a repeat call hands back the original release.
    if round_no in state["released"]:
        stored = state["released"][round_no]
        return {
            "state": _copy(state),
            "release": _copy_row(stored),
            "reports": (),
            "codes": ("already-released",),
        }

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
    width = len(parsed[0]["vector"]) if parsed else 0
    for rec in parsed:
        if len(rec["vector"]) != width:
            raise ValueError("dimension mismatch")

    # All writes go to this private copy; the caller's ledger stays untouched
    # whether the batch is refused or committed.
    ledger = _copy(state)
    dropped = _dropped_identities(ledger)
    client_rounds = _client_rounds(ledger)

    seen_in_batch = set()
    accepted = []
    reports = []
    total = [0.0] * width
    for rec in parsed:
        codes, clipped = _codes(ledger, rec, dropped, client_rounds)
        if rec["client"] in seen_in_batch:
            codes = tuple(sorted(set(codes) | {"duplicate-client"}))
        seen_in_batch.add(rec["client"])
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

    # Contributor threshold comes first: a thin batch is refused and the
    # budget ledger is not touched.
    if len(accepted) < MIN_CONTRIBUTORS:
        return {
            "state": ledger,
            "release": None,
            "reports": tuple(reports),
            "codes": ("insufficient-contributors",),
        }

    # Cumulative budget with ordered accumulation; exactly filling the cap
    # is allowed, going over is refused without charging.
    spent = float(ledger["spent"].get(round_no, 0.0))
    charged = round(spent + float(epsilon), PLACES)
    if charged > EPS_CAP:
        return {
            "state": ledger,
            "release": None,
            "reports": tuple(reports),
            "codes": ("budget-exhausted",),
        }

    scale = sensitivity(ledger["cap"]) / float(epsilon)
    noise = noise_for(scale, seed, len(total))
    row = {
        "sum": tuple(round(value, PLACES) for value in total),
        "noise": tuple(noise),
        "noisy": tuple(
            round(base + step, PLACES) for base, step in zip(total, noise)
        ),
        "epsilon": round(float(epsilon), PLACES),
        "contributors": len(accepted),
    }

    # Commit the whole release at once.
    ledger["spent"][round_no] = charged
    ledger["released"][round_no] = row
    for client in accepted:
        ledger["clients"][client] = round_no
    return {
        "state": ledger,
        "release": _copy_row(row),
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
