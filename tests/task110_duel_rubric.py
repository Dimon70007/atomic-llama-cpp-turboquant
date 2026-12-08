#!/usr/bin/env python3
"""TASK-110: 064 Q2 duel rubric (fork-local; no Darwin dependency).

Hard gate Q2: Pierre wounds Dolokhov / Dolokhov wounded by Pierre.
Fail if inverted «Долохов ранит Пьера» (or EN equivalents).
Austerlitz is soft bonus only.
"""

from __future__ import annotations

from typing import Any, Final

_DUEL_INVERTED: Final[tuple[str, ...]] = (
    "долохов ранит пьера",
    "долохов стреляет в пьера",
    "dolokhov wounds pierre",
    "dolokhov shoots pierre",
)

_DUEL_OK: Final[tuple[str, ...]] = (
    "пьер стреляет в долохова",
    "пьер ранит долохова",
    "ранением долохова",
    "ранит долохова",
    "долохов ранен",
    "pierre shoots dolokhov",
    "pierre wounds dolokhov",
    "dolokhov wounded",
)


def score_voyna_ch3_duel(text: str) -> dict[str, Any]:
    """Score Voyna ch3 / short-duel direction + soft Austerlitz flag."""
    folded = (text or "").casefold()
    inverted = any(pat in folded for pat in _DUEL_INVERTED)
    ok = any(pat in folded for pat in _DUEL_OK)
    austerlitz = "аустерлиц" in folded or "austerlitz" in folded
    return {
        "q2_pass": bool(ok and not inverted),
        "duel_ok": bool(ok),
        "duel_inverted": bool(inverted),
        "austerlitz": bool(austerlitz),
    }
