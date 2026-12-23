"""Delayed cue diagnostic. Run python3 capacity.py. No data download or fitted model needed.

Only a terminal state reaches a query-specific affine decoder. See results/capacity_plan.txt
for the design frozen before obtaining outcomes. The final cube includes all training strings.
Whole-word accuracy and hyperplane region bounds are post hoc audits of the same fits.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import torch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FIGURE = ROOT.parent / "figures" / "capacity.pdf" if ROOT.name == "artifact" else ROOT / "figures" / "capacity.pdf"
LENGTHS = (6, 7, 8, 12)
SEEDS = range(22001, 22033)
ARMS = ("zero", "tilt", "learn", "sum", "two", "delay6", "delayN", "gru")
RADII = (.001, .01, .1, .25)
DT = torch.float64
TOL = 1e-12
PI = math.pi
STEP = 16
LABELS = 512
FREQ = torch.tensor([1, 3, 5], dtype=DT) * (PI / 6)


def cube(n: int) -> torch.Tensor:
    """All sign strings in lexicographic order, shape (2**n, n)."""
    return torch.tensor(list(product((-1, 1), repeat=n)), dtype=DT)


def terminal(bits: torch.Tensor, angle: torch.Tensor | float) -> torch.Tensor:
    """Three simultaneous planar recursions. Return final coordinates (batch,6)."""
    phases = FREQ + angle
    c, s = phases.cos(), phases.sin()
    u = v = bits.new_zeros((len(bits), 3))
    for bit in bits.T:
        u, v = c*u - s*v + bit[:, None]/math.sqrt(3), s*u + c*v
    return torch.stack([u, v], 2).flatten(1)


def signed_shift(bits: torch.Tensor) -> torch.Tensor:
    """Exact six-slot integer code for the zero-offset recurrence in the F basis."""
    state = bits.new_zeros((len(bits), 6))
    for bit in bits.T:
        state = torch.cat([state[:, 1:], bit[:, None] - state[:, :1]], 1)
    return state


def encode(bits: torch.Tensor, arm: str, encoder=None) -> torch.Tensor:
    """No key argument. Each input is a sequence of genuine writes, not silent delays."""
    n = bits.size(1)
    if arm in ("zero", "sum"):
        state = signed_shift(bits)
        if arm == "sum":
            total = bits.sum(1, keepdim=True)/math.sqrt(n)
            state = torch.cat([state, total], dim=1)
        return state
    if arm == "two":
        return torch.cat([terminal(bits, -PI/12), terminal(bits, PI/12)], 1) / math.sqrt(2)
    if arm == "tilt":
        return terminal(bits, PI/8)
    if arm == "learn":
        return terminal(bits, encoder)
    if arm in ("delay6", "delayN"):
        size = 6 if arm == "delay6" else n
        # Streaming delay line. First cue access occurs after all shifts.
        h = bits.new_zeros((len(bits), size))
        for bit in bits.T:
            h = torch.cat([h[:, 1:], bit[:, None]], dim=1)
        return h
    if arm == "gru":
        _, last = encoder(bits[:, :, None])
        return last[0]
    raise ValueError(arm)


def affine_limits(n: int, d: int) -> dict:
    """Ceilings for n affine queries on a shared d-vector over all 2**n words."""
    # A sufficiently small downward bias shift removes negative-class ties
    # simultaneously on this finite set. Count open regions of n hyperplanes.
    words = 2**n
    regions = sum(math.comb(n, j) for j in range(min(n, d) + 1))
    # Every word outside the predicted sign patterns incurs at least one error.
    return dict(max_word_hits=regions, max_word_accuracy=regions / words,
                max_bit_accuracy=1 - (words - regions) / (words * n))


def oracle(n: int) -> dict:
    """Analytic constructions. None of these weights enters the online comparison."""
    words = cube(n)
    identity = torch.eye(n, dtype=DT)
    x = signed_shift(words)
    f = terminal(torch.eye(6, dtype=DT), 0).T
    err = (terminal(words, 0) @ f - x).abs().max().item()
    assert err < TOL
    groups = {}
    for code, b in zip(x.int().tolist(), words.int().tolist()):
        counts = groups.setdefault(tuple(code), [Counter() for _ in range(n)])
        for slot, bit in enumerate(b):
            counts[slot][bit] += 1
    bayes = [sum(max(group[i].values()) for group in groups.values()) for i in range(n)]
    p = n - 6
    paired = set(range(p)) | set(range(6, n))
    assert bayes == [len(words) * (3 if i in paired else 4)//4 for i in range(n)]
    # For 6 < n <= 12, x contains n-6 endpoint differences and 12-n singletons.
    # A pair of equal signs contributes no information about its common sign.
    dual = encode(identity, "two")
    gram_error = (dual @ dual.T - identity).abs().max().item()
    dual_recovery = (encode(words, "two") @ dual.T - words).abs().max().item()
    assert max(gram_error, dual_recovery) < TOL
    ranks = {a: int(torch.linalg.matrix_rank(encode(identity, a), atol=TOL, rtol=0))
             for a in ARMS if a not in ("learn", "gru")}
    assert ranks["zero"] == 6 and ranks["two"] == n and ranks["sum"] == min(7, n)
    case = dict(words=len(words), zero_classes=len(groups), zero_optimal_hits_by_bit=bayes,
                zero_coordinate_error=err, two_gram_error=gram_error,
                two_recovery_error=dual_recovery, linear_ranks=ranks)
    case["affine_limits_by_dim"] = {str(d): affine_limits(n, d) for d in sorted({6, 7, n, 12})}
    if n == 7:
        tilted = terminal(words, PI/8)
        g = terminal(torch.eye(6, dtype=DT), PI/8).T
        score = -torch.linalg.solve(g, tilted.T)[0]
        ref = 4*math.sin(PI/8)*words[:, 0] - words[:, 1]
        assert (score - ref).abs().max() < TOL and (score * words[:, 0] > 0).all()
        # Recover the endpoints from their sum and difference.
        extra = encode(words, "sum")
        inside = extra[:, :5]
        total = extra[:, 6]*math.sqrt(n) - inside.sum(1)
        diff = extra[:, 5]
        decoded = torch.cat([((total-diff)/2)[:, None], inside, ((total+diff)/2)[:, None]], 1)
        assert (decoded - words).abs().max() < TOL
        case.update(pi8_min_margin=float((score*words[:, 0]).min()),
                    pi8_hits=int((score*words[:, 0] > 0).sum()), sum_all_hits=int(decoded.numel()))
    return case


def stream(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return independent sign rows and uniform delayed cues. All arms share the same data."""
    rng = torch.Generator().manual_seed(100*seed+n)
    bits = torch.randint(2, (LABELS, n), generator=rng) * 2 - 1
    return bits.to(DT), torch.randint(n, (LABELS,), generator=rng)


@torch.no_grad()
def test(state: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, words: torch.Tensor) -> dict:
    """Final full-support performance. Per-position accuracy is averaged within each seed."""
    truth = words[:, :len(bias)]
    score = state @ w.T + bias
    correct = ((score > TOL) == (truth > 0))
    fractions = correct.double().mean(0)
    errors = (~correct).nonzero()
    example = None
    if len(errors):
        row, pos = errors[0].tolist()
        example = dict(bits=words[row].int().tolist(), position=1+pos, score=float(score[row, pos]))
    robustness = {}
    for radius in RADII:
        # Strict positive margin against every L2 perturbation, with a numerical buffer.
        robustness[str(radius)] = float((score*truth - radius*w.norm(dim=1) > TOL).double().mean())
    quantized = {}
    for dt in (torch.float16, torch.float32):
        rounded = state.to(dt).double() @ w.T + bias
        quantized[str(dt)] = float(((rounded > TOL) == (truth > 0)).double().mean())
    metrics = dict(accuracy=float(fractions.mean()), worst=float(fractions.min()),
                   positions=fractions.tolist(), perfect=bool(correct.all()), first_error=example,
                   near_zero=int((score.abs() <= TOL).sum()), min_margin=float((score*truth).min()),
                   robust_fraction=robustness, rounded_accuracy=quantized)
    if len(bias) == words.size(1):  # The first-only experiment cannot test the other bits.
        n = words.size(1)
        assert len(words) == 2**n
        hits = int(correct.all(1).sum())
        limit = affine_limits(n, state.size(1))
        assert hits <= limit["max_word_hits"]
        assert int(errors.size(0)) >= len(words) - hits
        assert metrics["accuracy"] <= limit["max_bit_accuracy"] + TOL
        assert metrics["perfect"] == (hits == len(words))
        metrics.update(word_hits=hits, word_accuracy=hits/len(words))
    return metrics


def train(n: int, seed: int, arm: str, mode: str, words: torch.Tensor) -> dict:
    """Stream 32 committed windows, each with one supervised position per string."""
    bits, cue = stream(n, seed)
    count = n if mode == "any" else 1
    if mode == "first":
        cue.zero_()
    encoder, optimizer = None, None
    d = {"two": 12, "sum": 7, "delayN": n}.get(arm, 6)
    k = 0
    if arm == "learn":
        encoder = torch.zeros((), requires_grad=True, dtype=DT)
        k = 1
    if arm == "gru":
        torch.manual_seed(seed)
        encoder = torch.nn.GRU(1, 6, batch_first=True, dtype=DT)
        k = sum(p.numel() for p in encoder.parameters())
        optimizer = torch.optim.Adam(encoder.parameters(), lr=.01)
    w, bias = torch.zeros(count, d, dtype=DT), torch.zeros(count, dtype=DT)
    steps = []
    issued = []
    for start in range(0, LABELS, STEP):
        batch, q = bits[start:start+STEP], cue[start:start+STEP]
        h = encode(batch, arm, encoder)
        score = (h*w[q]).sum(1) + bias[q]
        pred = score.detach() > TOL
        issued.extend(pred.int().tolist())
        target = batch[torch.arange(STEP), q]
        steps.append(int((pred == (target > 0)).sum()))
        grad = (score.detach() - target).clamp(-2., 2.) / STEP
        if encoder is not None:
            score.backward(grad)
            if optimizer is not None:
                optimizer.step()
                optimizer.zero_grad()
            else:
                with torch.no_grad():
                    encoder -= .002 * encoder.grad
                    encoder.grad.zero_()
        w.index_add_(0, q, -.48 * h.detach() * grad[:, None])
        bias.index_add_(0, q, -.072 * grad)
    with torch.no_grad():
        result = test(encode(words, arm, encoder), w, bias, words)
        if arm == "learn":
            result["final_theta"] = float(encoder)
        if arm == "gru":
            result["gru_state"] = {p: v.tolist() for p, v in encoder.state_dict().items()}
        result.update(n=n, seed=seed, mode=mode, arm=arm, state_dim=d,
                      trainable=count*(d+1)+k, readout=w.tolist(), bias=bias.tolist(),
                      window_hits=steps, predictions="".join(map(str, issued)),
                      online=sum(steps)/LABELS)
    return result


def aggregate(rows: list[dict]) -> dict:
    """Metrics are seed means; SD uses 31 degrees of freedom."""
    assert len(rows) == len(SEEDS)
    stats = {key: mean(r[key] for r in rows) for key in ("online", "accuracy", "worst")}
    stats.update(perfect_seeds=sum(r["perfect"] for r in rows),
                 worst_sd=stdev(r["worst"] for r in rows), accuracy_sd=stdev(r["accuracy"] for r in rows),
                 state_dim=rows[0]["state_dim"], trainable=rows[0]["trainable"],
                 positions=[mean(p) for p in zip(*(r["positions"] for r in rows))])
    for key in ("rounded_accuracy", "robust_fraction"):
        stats[key] = {k: mean(r[key][k] for r in rows) for k in rows[0][key]}
    if rows[0]["mode"] == "any":
        stats.update(word_accuracy=mean(r["word_accuracy"] for r in rows),
                     word_accuracy_sd=stdev(r["word_accuracy"] for r in rows))
    return stats


def experiment() -> None:
    """Paired streams. Distinguish algebraic feasibility from each learner's attained scores."""
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    summary = {}
    with (OUT / "capacity_seed.jsonl").open("w") as raw:
        for n in LENGTHS:
            words = cube(n)
            info = summary[n] = dict(analytic=oracle(n))
            for mode in ("first", "any"):
                info[mode] = {}
                for arm in ARMS:
                    rows = [train(n, s, arm, mode, words) for s in SEEDS]
                    for row in rows:
                        raw.write(json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n")
                    a = info[mode][arm] = aggregate(rows)
                    print(n, mode, arm, *(round(a[f], 6) for f in ("online", "accuracy", "worst")),
                          a["perfect_seeds"], flush=True)
    (OUT / "capacity.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


@torch.no_grad()
def recount_words(record: dict, words: torch.Tensor) -> None:
    """Rebuild all n late queries from the archived encoder and readout parameters."""
    encoder = record.get("final_theta")
    if record["arm"] == "gru":
        encoder = torch.nn.GRU(1, 6, batch_first=True, dtype=DT)
        encoder.load_state_dict({name: torch.tensor(value, dtype=DT)
                                 for name, value in record["gru_state"].items()})
    states = encode(words, record["arm"], encoder)
    w = torch.tensor(record["readout"], dtype=DT)
    bias = torch.tensor(record["bias"], dtype=DT)
    correct = ((states @ w.T + bias > TOL) == (words > 0))
    hits = len(words) - int((~correct).any(1).sum())
    assert hits == record["word_hits"] <= affine_limits(record["n"], states.size(1))["max_word_hits"]
    assert hits/len(words) == record["word_accuracy"]
    assert correct.double().mean(0).tolist() == record["positions"]
    assert (hits == len(words)) == record["perfect"]


def check_saved() -> dict:
    """Recount all runs and check dual-ring versus delay-line predictions at every cue."""
    torch.set_num_threads(1)
    summary = {int(n): info for n, info in json.loads((OUT / "capacity.json").read_text()).items()}
    rows = {}
    for line in (OUT / "capacity_seed.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = (r["n"], r["mode"], r["arm"], r["seed"])
        assert key not in rows
        rows[key] = r
    assert len(rows) == len(LENGTHS)*len(SEEDS)*2*len(ARMS)
    largest_deviation = 0.
    for n in LENGTHS:
        words = cube(n)
        verified = oracle(n)
        for field in ("zero_classes", "zero_optimal_hits_by_bit", "linear_ranks", "affine_limits_by_dim"):
            assert summary[n]["analytic"][field] == verified[field]
        dual = encode(words, "two")
        for mode in ("first", "any"):
            for arm in ARMS:
                subset = [rows[n, mode, arm, seed] for seed in SEEDS]
                assert aggregate(subset) == summary[n][mode][arm]
            for seed in SEEDS:
                bits, query = stream(n, seed)
                if mode == "first":
                    query.zero_()
                labels = bits[torch.arange(LABELS), query] > 0
                for arm in ARMS:
                    record = rows[n, mode, arm, seed]
                    if mode == "any":
                        recount_words(record, words)
                    decisions = torch.tensor([int(v) for v in record["predictions"]])
                    hits = (decisions == labels).view(-1, STEP).sum(1)
                    assert hits.tolist() == record["window_hits"]
                    assert hits.sum().item()/LABELS == record["online"]
                pair = [rows[n, mode, a, seed] for a in ("two", "delayN")]
                assert pair[0]["predictions"] == pair[1]["predictions"]
                scores = []
                for h, model in zip((dual, words), pair):
                    w = torch.tensor(model["readout"], dtype=DT)
                    scores.append(h @ w.T + torch.tensor(model["bias"], dtype=DT))
                assert torch.equal(scores[0] > TOL, scores[1] > TOL)
                largest_deviation = max(largest_deviation, float((scores[0]-scores[1]).abs().max()))
    print(f"Recounted {len(rows)} fits. Largest two-ring vs. register final score difference "
          f"{largest_deviation:.4g}.")
    return summary


def chart(data: dict) -> None:
    """Vector matrix of seed means. Reserve 100 for exact all-seed success."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, mid, blue = "#182636", "#506475", "#006999"
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 8.6, "text.color": ink, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": None,
    })
    fig = plt.figure(figsize=(170/25.4, 78/25.4))
    width, height = fig.get_size_inches() * 72
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set(xlim=(0, width), ylim=(0, height))

    def label(x: float, y: float, value: str, **kw) -> None:
        ax.text(x, height-y, value, va="center", **kw)

    def rectangle(x: float, y: float, w: float, h: float, color) -> None:
        ax.fill_between([x, x+w], height-y-h, height-y, color=color, linewidth=0)

    def tone(rate: float):
        # A continuous blue scale above 50% and rust below. Exact values are printed.
        end = (0, 105, 153) if rate >= .5 else (176, 71, 0)
        opacity = min(1, 2*abs(rate-.5))
        return tuple((247+(v-247)*opacity)/255 for v in end)

    codes = [
        ("zero", "Ring, zero offset"), ("learn", "Ring, learned offset"),
        ("tilt", "Ring, fixed π/8"), ("sum", "Ring + sum"),
        ("two", "Two rings"), ("delayN", "Register, n slots"),
        ("delay6", "Register, 6 slots"), ("gru", "GRU, 6 units"),
    ]
    panels = [
        ("(a)  First bit", "first", "accuracy"),
        ("(b)  Mean over bits", "any", "accuracy"),
        ("(c)  Worst bit", "any", "worst"),
    ]
    label(2, 9, "Encoder", weight="bold", size=9.5)
    label(2, 27, "Terminal state", color=mid)
    label(91, 27, "Dim.", color=mid, ha="center")
    dimensions = [6, 6, 6, 7, 12, "n", 6, 6]
    x0, step, dx, dy = 105, 127.5, 29.6, 19.3
    for r, ((arm, name), dimension) in enumerate(zip(codes, dimensions)):
        y = 46 + dy*r
        label(2, y, name, size=8.7)
        label(91, y, str(dimension), ha="center", color=mid, weight="bold")
        for k, (title, mode, key) in enumerate(panels):
            left = x0 + step*k
            if not r:
                label(left+dx*2, 9, title, ha="center", size=9.5, weight="bold")
            for j, n in enumerate(LENGTHS):
                center = left + (j+.5)*dx
                rate = data[n][mode][arm][key]
                if not r:
                    label(center, 27, str(n), ha="center", color=mid)
                rectangle(center-dx/2+.4, y-dy/2+.4, dx-.8, dy-.8, tone(rate))
                number = "100" if rate == 1 else ">99.9" if rate >= .9995 else f"{rate*100:.1f}"
                label(center, y, number, ha="center", color="white" if rate > .845 else ink)
    label(2, 207, "Columns give the number of writes n.", color=mid)
    label(239, 207, "Accuracy (%)", weight="bold")
    label(309, 207, "50", ha="center", color=mid)
    for i in range(80):
        rectangle(320+1.69*i, 203, 2.24, 8, tone(.5 + i/(2*79)))
    label(468, 207, "100", ha="center", color=blue)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, metadata={k: None for k in
                ("Author", "Creator", "Producer", "CreationDate", "ModDate")})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-results", action="store_true",
                        help="Verify the archived metrics and redraw the figure without training.")
    if not parser.parse_args().from_results:
        experiment()
    chart(check_saved())
