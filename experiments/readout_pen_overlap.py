"""Post hoc E3 bound for a fixed binary rule shared by C and D.

Uses only the digit-count manifest. It does not inspect learned models.
"""
from fractions import Fraction
import json
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[1] / "analysis/results"
SIDES = ((0, 1, 5, 6), (2, 3, 4, 7, 8, 9))


def shared_ceiling(count: list[int]) -> Fraction:
    """Exact maximum population macro accuracy, given uniform subset and attribute."""
    if len(count) != 10 or min(count) < 0:
        raise ValueError("Expected nonnegative trajectory counts per digit")
    overlap = Fraction(0)
    for side in SIDES:
        for z in side:
            parity_size = sum(count[d] for d in side if d % 2 == z % 2)
            threshold_size = sum(count[d] for d in side if d // 5 == z // 5)
            if min(parity_size, threshold_size) == 0:
                raise ValueError("A generator stratum is empty")
            if z % 2 != z // 5:
                overlap += Fraction(count[z], 4 * max(parity_size, threshold_size))
    return 1 - overlap / 2


def main() -> None:
    """Reconstruct both process and endpoint ceilings from the archived counts."""
    record = json.loads((RESULTS / "readout_pen.json").read_text())
    out = {"source": record["source"], "scope": "post_hoc_generator_macro_ceiling"}
    for key, split in record["data"]["splits"].items():
        cap = shared_ceiling(split["digits"])
        out[key] = {"exact": str(cap), "ceiling": float(cap), "below_80": cap < Fraction(4, 5)}
    (RESULTS / "readout_pen_overlap.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
