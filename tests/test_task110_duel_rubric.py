"""Unit tests for TASK-110 duel rubric + quality stamp helpers."""

from __future__ import annotations

from pathlib import Path

from task110_duel_rubric import score_voyna_ch3_duel
from task110_quality_stamp import _first_diff, _parse_accepts, stamp


def test_q2_ok_and_inverted() -> None:
    ok = score_voyna_ch3_duel("Пьер ранит Долохова на дуэли.")
    assert ok["duel_ok"] is True
    assert ok["duel_inverted"] is False
    assert ok["q2_pass"] is True
    bad = score_voyna_ch3_duel("Долохов ранит Пьера.")
    assert bad["duel_inverted"] is True
    assert bad["q2_pass"] is False


def test_first_diff_and_accepts() -> None:
    d = _first_diff("abc", "axc")
    assert d["match"] is False
    assert d["index"] == 1
    acc = _parse_accepts("draft acceptance = 0.88000\n", "")
    assert acc["draft_acceptance_rate"] == 0.88
    assert acc["h2_reject_skip_falsified"] is True
    assert acc["mtp_engaged"] is True


def test_stamp_writes_quality(tmp_path: Path) -> None:
    cells = tmp_path / "cells"
    nomtp = cells / "ub0512-nomtp"
    mtp = cells / "ub0512-mtp"
    nomtp.mkdir(parents=True)
    mtp.mkdir(parents=True)
    (nomtp / "generation.txt").write_text("Пьер ранит Долохова.\n", encoding="utf-8")
    (mtp / "generation.txt").write_text("Пьер стреляет мимо.\n", encoding="utf-8")
    (mtp / "mtp-evidence.txt").write_text(
        "draft acceptance = 0.50000\n", encoding="utf-8"
    )
    (mtp / "cli.log").write_text("draft acceptance = 0.50000\n", encoding="utf-8")
    payload = stamp(tmp_path)
    assert (tmp_path / "quality.json").is_file()
    assert (tmp_path / "quality.md").is_file()
    assert payload["first_diff"]["match"] is False
    assert payload["accepts"]["h2_reject_skip_falsified"] is True
    assert payload["nomtp_rubric"]["q2_pass"] is True
