"""Render cohort IV admission, behavior and paired first-D replays from go24.json."""
from __future__ import annotations

from plot_evidence import BLUE, GRID, INK, MID, RUST, axes, export, label, plt, read


POLICIES = {
    "combined": "Private, mixed (Both)",
    "shared": "Shared, mixed",
    "isolated": "Private, separate",
    "shared_isolated": "Shared, separate",
    "expand": "Growth only",
    "fixed": "Fixed heads",
    "correlation": "Correlation*",
}
MODES = ("complete", "split", "balanced", "independent")
STEP = 15
WIDTHS = (44, 33, 43, 56)


def records() -> dict:
    """Recount the three outcomes and intervention effects from paired streams."""
    study = read("go24.json")
    streams = study["streams"]
    assert [r["seed"] for r in streams] == list(range(23001, 23064, 2))
    assert [r["order"] for r in streams] == ["CDACBDBA", "DCBDACAB"] * 16
    values = {}
    for mode in MODES:
        runs = [s["runs"][mode] for s in streams]
        for arm in POLICIES:
            outcomes = [r[arm] for r in runs]
            growth = sum(r["D"]["grow"] for r in outcomes)
            joint = sum(r["joint"] for r in outcomes)
            online = sum(r["hits"] for r in outcomes) / (32 * 512)
            check = study["summary"][mode][arm]
            assert (growth, joint, online) == (check["D"]["grow"], check["joint"], check["online"])
            if arm in ("correlation", "fixed"):
                assert not growth and check["labels"] == 640
                growth = None
            else:
                assert check["labels"] == 1152
            values[arm, mode] = growth, joint, 100 * online

        base = [r["combined"] for r in runs]
        replay = [r.get("forced", r["combined"]) for r in runs]
        fork = study["forks"][mode]
        assert not fork["blocked"]
        assert sum("forced" in r for r in runs) == fork["changed"]
        assert all(("forced" in r) != r["combined"]["D"]["grow"] for r in runs)
        assert all(r["D"]["grow"] for r in replay)
        before = sum(a["joint"] for a in base)
        after = sum(b["joint"] for b in replay)
        assert after == fork["forced_policy"]["joint"]
        assert sum(r["hits"] for r in replay) == fork["forced_policy"]["hits"]
        paired = study["paired_pp"][mode]["online"]["forcing"]
        delta = 100 * sum(b["hits"] - a["hits"] for a, b in zip(base, replay)) / (32 * 512)
        assert delta == paired["mean"]
        values["replay", mode] = before, after, delta, paired["ci"]
    return values


def matrix(fig, values: dict, index: int, title: str, start: int, top: int) -> None:
    """Print every cell with a common sequential color scale within each metric."""
    label(fig, start, top + 29, title, size=9.6, weight="bold")
    x = start
    for mode, width in zip(MODES, WIDTHS):
        center = x + width / 2
        label(fig, center, top + 11, mode.capitalize(), ha="center", size=8.3)
        for i, arm in enumerate(POLICIES):
            cy = top - (i + .5) * STEP - (4 if i >= 4 else 0)
            value = values[arm, mode][index]
            if value is None:
                label(fig, center, cy, "–", size=10, ha="center", color=MID)
                continue
            fraction = (value - 70) / 30 if index == 2 else value / 32
            assert 0 <= fraction <= 1
            dark = (0, 105, 153) if index != 2 else (67, 42, 119)
            color = tuple(((1-fraction)*a + fraction*b)/255
                          for a, b in zip((241, 246, 249), dark))
            fw, fh = fig.get_size_inches() * 72
            fig.add_artist(plt.Rectangle(((x+.5)/fw, (cy-STEP/2+.5)/fh),
                                         (width-1)/fw, (STEP-1)/fh,
                                         transform=fig.transFigure, fc=color, lw=0))
            text = f"{value:.2f}" if index == 2 else str(value)
            label(fig, center, cy, text, size=8.8, ha="center",
                  color="white" if fraction > .60 else INK)
        x += width


def render(values: dict) -> None:
    """Arrange the two factorial controls by mixing, followed by three baselines."""
    fig = plt.figure(figsize=(6.5, 4.60))
    for top in (294, 137):
        label(fig, 1, top + 11, "State, scores", color=MID, size=8.5, weight="bold")
        for i, (arm, title) in enumerate(POLICIES.items()):
            cy = top - (i + .5) * STEP - (4 if i >= 4 else 0)
            label(fig, 1, cy, title, size=8.65, color=BLUE if arm == "combined" else INK,
                  weight="bold" if arm == "combined" else "normal")
    matrix(fig, values, 0, "(a)  Growth at first D (of 32)", 96, 294)
    matrix(fig, values, 1, "(b)  Joint passes (of 32)", 291, 294)
    matrix(fig, values, 2, "(c)  Online accuracy (%)", 96, 137)

    label(fig, 291, 166, "(d)  Forced growth at first D (Both)", size=9.6, weight="bold")
    label(fig, 291, 148, "Schedule", size=8.3)
    label(fig, 365, 148, "Joint", size=8.3, ha="center")
    label(fig, 431, 148, "Online gain (pp)", size=8.3, ha="center")
    effect = axes(fig, 396, 57, 68, 80)
    effect.set(xlim=(0, 11), xticks=[0, 5, 10], ylim=(-.5, 3.5), yticks=[])
    effect.set_axisbelow(True)
    effect.grid(axis="x", lw=.5, color=GRID)
    for i, mode in enumerate(MODES):
        before, after, gain, (lo, hi) = values["replay", mode]
        cy = 127 - i * 20
        label(fig, 291, cy, mode.capitalize(), size=8.5)
        label(fig, 365, cy, f"{before} → {after}", size=8.8, ha="center", color=INK)
        effect.plot([lo, hi], [3-i]*2, lw=1.5, color=RUST)
        effect.plot(gain, 3-i, "o", color=RUST, ms=4, clip_on=False)
        effect.text(1.15, 3-i, f"{gain:.2f}", va="center", color=RUST, size=8.25)
    label(fig, 291, 34, "Diagnostic replay. Paired 95% intervals.", size=8.35, color=MID)
    label(fig, 1, 9, "* Correlation uses behavioral criteria only, without anchor checks. A dash means no admission decision.",
          size=8.35, color=MID)
    export(fig, "bridge")


if __name__ == "__main__":
    render(records())
