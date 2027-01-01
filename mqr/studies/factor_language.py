"""E8 question bodies for any two distinct first-placement predicates.

Only English text leaves this generator. All four operators are symmetric.
"""
from __future__ import annotations

from numbers import Integral

FAMILIES = ("T", "P", "H", "G", "V")
OPS = (9, 6, 8, 14)
_COLORS = ("Black", "White", "Black", "White")

# Endings follow OPS order. The operands of V are *negated* before the question.
_ENDINGS = {
    "T": ("Are the descriptions either both accurate or both inaccurate?",
          "Is exactly one description accurate?",
          "Is each description accurate?",
          "Is at least one description accurate?"),
    "P": ("Do the two searches succeed together or fail together?",
          "Does one search succeed while the other fails?",
          "Do the two searches both succeed?",
          "Does at least one search succeed, including when both do?"),
    "H": ("Is the count even?",
          "Is the count odd?",
          "Does the count reach two?",
          "Is the count greater than zero?"),
    "G": ("would your answers match?",
          "would you give opposite answers?",
          "would you answer affirmatively in both instances?",
          "would you answer affirmatively in one or both instances?"),
    "V": ("Do the statements match in truth value?",
          "Is one statement true and the other false?",
          "Are both statements false?",
          "Is at least one statement false?"),
}


def _phrase(family: str, index: int) -> str:
    color = _COLORS[index]
    upper = index < 2
    half = "upper" if upper else "right"
    if family == "T":
        return f"{color} first played in the {half} half."
    if family == "P":
        band = "top five rows" if upper else "five rightmost columns"
        return f"the {band} for {color}'s very first stone"
    if family == "H":
        band = "rows 6 through 10" if upper else "columns F, G, H, J and K"
        return f"{color}'s opening move was in one of the {band}."
    if family == "G":
        side = "above the horizontal midline" if upper else "to the right of the vertical midline"
        return f"whether {color}'s first placement was {side}"
    return f"{color} did not place its first stone in the {half} half."


def bodies(family: str, i: int, j: int, op: int) -> str:
    """Render a body without the shared board prefix or answer suffix.

    Indices 0..3 are Black upper, White upper, Black right and White right.
    Truth masks 9, 6, 8 and 14 mean equality, exclusive OR, AND and inclusive OR.
    G reverses the supplied order. V asks about the negated predicates.
    """
    if not isinstance(family, str) or family not in FAMILIES:
        raise ValueError("Unknown question family")
    if not all(isinstance(x, Integral) and not isinstance(x, bool) for x in (i, j, op)):
        raise ValueError("Operand indices and operator must be integers")
    if i == j or not (0 <= i < 4 and 0 <= j < 4) or op not in OPS:
        raise ValueError("Expected different indices in 0..3 and a supported truth mask")
    first, second = _phrase(family, i), _phrase(family, j)
    ending = _ENDINGS[family][OPS.index(op)]
    if family == "T":
        return f"Check these descriptions against the game record. {first} {second} {ending}"
    if family == "P":
        return f"Search {first}. Then search {second}. {ending}"
    if family == "H":
        return f"Count how many of the following conditions hold. {first} {second} {ending}"
    if family == "G":
        return f"After checking {second} and {first}, {ending}"
    return f"Assess these two negative statements about the opening. {first} {second} {ending}"
