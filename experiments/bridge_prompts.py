"""Only the public questions are encoded. Neither rule IDs nor truth bits enter the student."""

FIRST = ("upper", "upper", "right", "right", "lower", "lower", "left", "left")
COMPARISONS = (
    ("same", "upper or lower"),
    ("same", "left or right"),
    ("different", "upper or lower"),
    ("different", "left or right"),
)


def questions(paraphrase: bool = False) -> tuple[str, ...]:
    """Return twelve English questions, with A denoting true and B false."""
    lines = []
    for i, side in enumerate(FIRST):
        color = ("Black", "White")[i % 2]
        if paraphrase:
            lines.append(f"Was the opening stone played by {color} in the {side} half?")
        else:
            lines.append(f"Was {color}'s first move in the {side} half of the board?")
    for relation, sides in COMPARISONS:
        if paraphrase:
            lines.append(f"Considering the {sides} halves, were the opening stones of Black "
                         f"and White on {relation} sides?")
        else:
            lines.append(f"Were Black's first move and White's first move in the "
                         f"{relation} halves of the board ({sides})?")
    return tuple("10x10 Go. Rows 6-10 are upper. Columns F-K are right. " + text
                 + " Answer A for yes or B for no. Answer:" for text in lines)


QUESTIONS = questions() + questions(True)
