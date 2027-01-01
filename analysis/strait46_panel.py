"""E46. The fixed CPU Go predictor and two signed answer sets on a fresh panel."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from analysis import strait41_audit as independent
from analysis import strait41_score as score
from analysis import strait46_panel_audit as audit
from analysis.strait41_audit import check
from analysis.strait46_panel_audit import digest
from experiments import crossing42_scale as scale
from experiments import soundings45_fusion as live
from experiments import strait46_panel as panel

OUT = panel.env.DATA / 'strait46_panel_score.json'
ARCHIVE = panel.OUT.with_suffix('.npz')
FIT = panel.env.DATA / 'crossing42_fit_more.json'


def sources() -> dict:
    """Bind data, readout, audit and evaluation programs before scoring."""
    files = (panel.OUT, audit.OUT, FIT, Path(__file__), Path(audit.__file__),
             Path(live.__file__), Path(score.__file__), Path(independent.__file__),
             panel.env.ROOT/'experiments/crossing42_predict.py',
             panel.env.ROOT/'mqr/studies/strait41_alias.py',
             panel.env.ROOT/'mqr/studies/crossing42_shape.py',
             panel.env.ROOT/'mqr/studies/strait41_tape.py')
    return {p.name: digest(p) for p in files}


def answer_key(raw: np.ndarray, points: np.ndarray) -> tuple:
    """Return both [9,B,120] signed answers and true equalities in integer units."""
    fields = score.fields(raw, points, True)
    answers = {}
    for sign in (1, -1):
        choices = score.picks(sign*fields, points, True)
        alt, _, tie = independent.decisions(sign*raw, points, True)
        check(np.array_equal(choices, alt), 'wrong signed teacher')
        answers[sign] = choices
    check(np.array_equal(answers[1] == answers[-1], tie), 'incorrect handling of sign or tie')
    return answers, tie


def collect(rows: list) -> tuple:
    """Obtain live menus via the orthogonal history and maps via direct history."""
    report = json.loads(FIT.read_bytes())
    check(report['inputs'] == scale.inputs('more'), 'changed training inputs')
    model = live.Grid('more')
    check(len(model.networks) == 2 and model.ids.numel() == 800, 'expected two eight-view models')
    maps, menus = [], []
    for row in rows:
        history, pts = row['history'], row['points']
        menus.append(model.menu(history, 0, -1, pts))
        maps.append(model.field(history, direct=True))
    return np.stack(maps), np.stack(menus).transpose(2, 0, 1), model.fingerprints


def verify(rows: list, maps: np.ndarray, x: np.ndarray) -> tuple:
    """Check the actual [9,B,16] utilities against independent integer operators."""
    points = np.array([row['points'] for row in rows])
    raw = np.array([row['ownership'] for row in rows])
    answers, tie = answer_key(raw, points)
    check(x.shape == (9, len(rows), 16) and np.isfinite(x).all(), 'invalid action scores')
    ref = score.fields(maps, points)
    error = float(np.abs(x-ref).max())
    check(error < 1.e-12, 'direct and live utilities disagree')
    results = {}
    for sign, truth in answers.items():
        acted = score.picks(sign*x, points)
        direct = independent.decisions(sign*maps, points, False)[0]
        check(np.array_equal(acted, direct), 'changed preference')
        totals = (acted == truth).sum((1, 2))
        results[str(sign)] = dict(correct=totals.tolist(), passed=(5*totals >= 4*len(rows)*120).tolist())
    summary = dict(per_task=len(rows)*120, by_sign=results, ties_by_task=tie.sum((1, 2)).tolist(),
                   max_utility_error=error)
    return summary, answers, points


def cases() -> tuple:
    """E45-compatible menu, signed answers, candidate points and D4 isolation keys."""
    details = audit.check_inputs()
    report = json.loads(OUT.read_bytes())
    check(report['sources'] == sources() and report['arrays'] == digest(ARCHIVE),
          'changed E46 scores or sources')
    rows = panel.load()
    with np.load(ARCHIVE, allow_pickle=False) as archive:
        maps, x = archive['online_more_scores'], archive['x']
    summary, answers, points = verify(rows, maps, x)
    check(summary == report['summary'] and summary['ties_by_task'] == details['ties_by_task'],
          'inconsistent E46 summary')
    first, positions = previous_boards(rows)
    seen = first | positions
    check(len(seen) == details['distinct_union'], 'incomplete E46 exclusion set')
    return x, None, answers, points, seen


def previous_boards(rows: list) -> tuple:
    """Replay legal positions, retaining each opening and all three labeled times."""
    return audit.previous.validate(rows, panel.INDICES)


def main() -> None:
    torch.set_num_threads(1)
    details = audit.check_inputs()
    keys = sources()
    rows = panel.load()
    maps, x, weights = collect(rows)
    summary, _, _ = verify(rows, maps, x)
    check(summary['ties_by_task'] == details['ties_by_task'], 'tie counts')
    check(keys == sources(), 'changed evaluation inputs')
    arrays = dict(online_more_scores=maps, x=x)
    if ARCHIVE.exists():
        with np.load(ARCHIVE, allow_pickle=False) as archived:
            check(set(archived) == set(arrays), 'different E46 archive schema')
            for name, array in arrays.items():
                np.testing.assert_array_equal(array, archived[name])
    else:
        with ARCHIVE.open('xb') as f:
            np.savez_compressed(f, **arrays)
    report = dict(sources=keys, arrays=digest(ARCHIVE), weights=weights, summary=summary,
                  panels=360, original_views=360*3*8*2, direct_views=360*3*8*2)
    if OUT.exists():
        check(json.loads(OUT.read_bytes()) == report, 'different E46 score')
    else:
        with OUT.open('x') as f:
            json.dump(report, f, indent=1, allow_nan=False)
    data = cases()
    print(data[0].shape, len(data[-1]), summary)


if __name__ == '__main__':
    main()
