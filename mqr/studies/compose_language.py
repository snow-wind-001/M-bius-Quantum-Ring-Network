"""English bodies for cross-axis compositions and two new test families.

The ordinal in a returned list is only a corpus index. The encoder sees strings.
"""
from __future__ import annotations

FAMILIES = ('T0', 'T1', 'T2', 'H0', 'H1', 'H2', 'G0', 'G1')
SIDES = ('upper', 'right', 'lower', 'left')
ALT = ('top', 'right', 'bottom', 'left')
COORDS = ('rows 6 to 10', 'columns F G H J K', 'rows 1 to 5', 'columns A B C D E')


def extra_bodies(family: str) -> list[str]:
    """Rules 0..11 in the new test families. No model, board or answer required."""
    if family not in ('G0', 'G1'):
        raise ValueError('Expected a new test family')
    single = []
    for j, side in enumerate(SIDES):
        for color in ('Black', 'White'):
            if family == 'G0':
                single.append(f"Trace {color}'s moves back to the very first one. "
                              f"Did it land in the {side} half?")
            else:
                single.append(f"Looking only at the {ALT[j]} half, would you find "
                              f"the stone with which {color} began?")
    pair = []
    for different in (False, True):
        for split in ('upper and lower', 'left and right'):
            if family == 'G0':
                outcome = 'opposite halves' if different else 'one and the same half'
                pair.append(f"Divide the board into {split} halves. Did the stone White "
                            f"played first and the stone Black played first land in {outcome}?")
            else:
                outcome = "one in each half" if different else "both in a single half"
                pair.append(f"Keep only the opening stone of each color. With a split into "
                            f"{split} halves, are those two stones {outcome}?")
    return single + pair


def cross_bodies(family: str) -> list[str]:
    """Rules 12..19, grouped by equality, inequality, conjunction and inclusive union."""
    if family not in FAMILIES:
        raise ValueError('Unknown prompt family')
    pairs = []
    for b, w in ((0, 1), (1, 0)):
        black = f"Black's first move was in the {SIDES[b]} half"
        white = f"White's first move was in the {SIDES[w]} half"
        by_color = (f"Black opened in the {SIDES[b]} half",
                    f"White opened in the {SIDES[w]} half")
        top = (f"Black's first stone is in the {ALT[b]} half",
               f"White's first stone is in the {ALT[w]} half")
        within = (f"Black's initial play was in {COORDS[b]}",
                  f"White's initial play was in {COORDS[w]}")
        if family == 'T0':
            ask = (f"Consider two claims. {black}. {white}. ")
            row = [ask + q for q in ("Do they have the same truth value?",
                                      "Do they have different truth values?",
                                      "Are both claims true?",
                                      "Is at least one claim true, possibly both?")]
        elif family == 'T1':
            a, c = by_color
            row = [f"Is it true that {a} if and only if {c}?",
                   f"Consider the statements '{a}' and '{c}'. Is exactly one true?",
                   f"Is it true that {a} and {c}?",
                   f"Is it true that {a} or {c}, or both?"]
        elif family == 'T2':
            a, c = top
            row = [f"Do the statements '{a}' and '{c}' agree in truth value?",
                   f"Do the statements '{a}' and '{c}' disagree in truth value?",
                   f"Are '{a}' and '{c}' both correct?",
                   f"Is at least one of '{a}' and '{c}' correct?"]
        elif family == 'H0':
            ask = (f"For the first move of each player, check the {SIDES[b]} half for Black "
                   f"and the {SIDES[w]} half for White. ")
            row = [ask + q for q in ("Do both players meet their conditions, or do both fail?",
                                      "Does only one player meet the condition for that color?",
                                      "Does each player meet the condition for that color?",
                                      "Does at least one player meet the condition for that color?")]
        elif family == 'H1':
            a, c = top
            tail = f" Check '{a}' and '{c}'."
            row = [q + tail for q in ("Are the next two claims both true or both false?",
                                       "Is one of the next two claims true and the other false?",
                                       "Can you confirm both of the following claims?",
                                       "Can you confirm either or both of the following claims?")]
        elif family == 'H2':
            a, c = within
            row = [f"Do '{a}' and '{c}' have identical truth values?",
                   f"Do '{a}' and '{c}' have unequal truth values?",
                   f"Is it the case that {a} and {c}?",
                   f"Is it the case that {a} or {c}, including the possibility of both?"]
        elif family == 'G0':
            ask = (f"Give White a point for opening in the {SIDES[w]} half. Give Black "
                   f"a point for opening in the {SIDES[b]} half. ")
            row = [ask + q for q in ("Would their scores be tied?", "Would one player lead?",
                                      "Would the total be two points?", "Would the total be positive?")]
        else:
            ask = (f"Mark a box if White starts in the {ALT[w]} half and mark a separate "
                   f"box if Black starts in the {ALT[b]} half. ")
            row = [ask + q for q in ("Are the boxes either both marked or both blank?",
                                      "Is just one box marked?",
                                      "Are there two marks?", "Is there at least one mark?")]
        pairs.append(row)
    return [q for relation in zip(*pairs) for q in relation]
