"""Public smoke tests for the private aggregation release."""

from __future__ import annotations

import pytest

from paggr import (
    aggregate,
    budget_left,
    clip_contribution,
    noise_for,
    parse_report,
    screen,
    sensitivity,
    summary,
)


def _state(round_no=1, cap=4.0, spent=None, clients=None, dropped=(), released=None):
    return {
        "round": round_no,
        "cap": cap,
        "spent": dict(spent or {}),
        "clients": dict(clients or {}),
        "dropped": tuple(dropped),
        "released": dict(released or {}),
    }


def test_report_folding_and_bounds() -> None:
    record = parse_report("  CLI-9 | 2 | v=1.5,-2 | zz=1 | v=8 ")
    assert record["client"] == "cli-9"
    assert record["round"] == 2
    assert record["vector"] == (1.5, -2.0)
    assert record["warnings"] == ["duplicate:v", "unknown:zz"]
    assert len(parse_report("cli-9|2|v=" + ",".join(["1"] * 8))["vector"]) == 8
    with pytest.raises(ValueError):
        parse_report("cli-9|2|v=" + ",".join(["1"] * 9))


def test_contribution_bounding_is_symmetric() -> None:
    assert clip_contribution((6.0, -6.0, 2.0), 4.0) == (4.0, -4.0, 2.0)
    assert clip_contribution((4.0, -4.0), 4.0) == (4.0, -4.0)
    assert clip_contribution((0.25,), 1.0) == (0.25,)
    assert sensitivity(4.0) == 8.0
    with pytest.raises(ValueError):
        clip_contribution((1.0,), 0)


def test_noise_is_seeded_and_scales() -> None:
    base = noise_for(1.0, 7, 4)
    assert noise_for(1.0, 7, 4) == base
    assert noise_for(1.0, 8, 4) != base
    assert len(set(base)) == 4
    scaled = noise_for(2.0, 7, 4)
    assert all(abs(2.0 * value - step) < 1e-5 for value, step in zip(base, scaled))
    assert noise_for(0.0, 7, 2) == (0.0, 0.0)


def test_screening_consults_the_roster_and_the_ledger() -> None:
    state = _state(dropped=("drop-me",))
    assert screen(state, {"client": "DROP-ME", "round": 1, "vector": (1.0,)})["codes"] == (
        "dropped-client",
    )
    assert screen(state, {"client": "other-1", "round": 1, "vector": (1.0,)})["codes"] == ()
    seen = _state(clients={"other-1": 1})
    assert screen(seen, {"client": "other-1", "round": 1, "vector": (1.0,)})["codes"] == (
        "duplicate-client",
    )
    bounded = screen(_state(), {"client": "other-1", "round": 1, "vector": (9.0,)})
    assert bounded["codes"] == ("bounded",)
    assert bounded["vector"] == (4.0,)
    assert bounded["ok"] is True


def test_aggregate_gates_and_is_atomic() -> None:
    state = _state()
    thin = ["a-1|1|v=1,1", "a-2|1|v=1,1"]
    short = aggregate(state, thin, 1, 0.5, 11)
    assert short["release"] is None
    assert short["codes"] == ("insufficient-contributors",)
    assert short["state"]["spent"] == {}
    assert state == _state()
    batch = ["a-1|1|v=1,1", "a-2|1|v=2,0", "a-3|1|v=-1,3"]
    ok = aggregate(state, batch, 1, 0.5, 11)
    assert ok["codes"] == ()
    assert ok["release"]["contributors"] == 3
    assert ok["release"]["sum"] == (2.0, 4.0)
    assert ok["release"]["noise"] == noise_for(16.0, 11, 2)
    assert ok["state"]["spent"] == {1: 0.5}
    assert state == _state()
    again = aggregate(ok["state"], batch, 1, 0.5, 11)
    assert again["codes"] == ("already-released",)
    assert again["release"] == ok["release"]
    assert again["state"]["spent"] == {1: 0.5}
    assert budget_left(ok["state"]) == 0.5
    assert summary(ok["state"])["contributors"] == 3