"""Build a deterministic reproducibility archive. Run from the repository root."""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import inspect
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
README = """# Online routing and memory experiments

This supplement contains the training, evaluation and audit programs, unit tests,
anonymized prediction traces and generated experiment summaries. All experimental
data come from the local game and history generators. No external datasets, keys,
network requests or pre-trained weights are required.

## AI assistance and reproducibility

ChatGPT (OpenAI, model version not recorded) supported research discussions
and simulated review of an earlier manuscript. OpenAI Codex (GPT-6) assisted
with experimental design, mathematical checks, simulation and analysis code,
interpretation of results, plotting scripts and diagram layout. The archived
programs compute task labels from explicit rules and record the learner's
predictions before feedback. Neither language model is called during training,
evaluation or replay. The commands below allow readers to check the recorded
decisions, reconstruct scores and run the numerical tests locally.

## Quick start

Extract the archive to an empty directory and run the commands below from the
directory containing this README. Use a writable copy for full regeneration.
The archive already contains the input records for every analysis below.
Some commands overwrite generated summaries and figures. Check the manifest
before running them and keep an unchanged copy for comparison.
The recorded runs used CPython 3.12.11 and PyTorch 2.8.0 on Linux x86-64.
All model calculations use the CPU. The installed PyTorch build had a cu128
suffix. A GPU is unnecessary. The source assumes Python 3.10 or newer.
The Python requirements include NumPy and Matplotlib for the new experiments
and plots. Install with `python3 -m pip install -r requirements.txt`. To verify
the extracted files on Linux, run `sha256sum -c SHA256SUMS` before regenerating
any data. Source imports use the neutral package name `learner`.

To recompute results for cohorts I–III with the standard library alone, run
the following commands. The first checks individual seed records and compares them
with the archived aggregates. The output also contains the discordance counts
and two-sided exact matched tests of joint success. The unadjusted tests assume
independent fair signs of discordance under the null. Comparisons with zero
discordances have null p-values in the JSON. They do not establish equivalence.

~~~sh
python3 audit_paper.py --output recount.json
python3 seven.py
~~~

To check the new records, test the model and replay training from generated
data, run the following commands. A single worker is sufficient. The replay
compares training in cohorts I–III except wall time, then repeats both game
modes of the combined hybrid model. Floating point or random generator differences
across Python, PyTorch and CPU versions can affect strict equality. Keep Python
assertions enabled. No checkpoint is needed for these commands.

~~~sh
export PYTHONPATH=.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 audit_go23.py
python3 -m unittest discover -s . -p 'test_go2[234]*.py'
python3 identifiability.py
python3 check_jacobian.py > recomputed_jacobian.json
python3 analysis/go22_verify.py --workers 6
~~~

For cohorts I–III the expected counts are 544 fitted trajectories, 17,408 adaptation windows,
17,408 archived game traces and 2,044,644 plies. The replay repeats 512 games.
Each of the three data cohorts uses 16 seeds, with eight seeds per order.
The same seeds, task streams and openings are shared across relevant conditions.
Treat a data seed within a study as the paired unit. Several protocols share
openings. Only 384 opening histories are distinct across all trials.

## Replication and supplementary controls

* `analysis/go23_plan.md` specifies the supervised comparison. The sixteen
  historical streams and 32 new streams have separate summary blocks in
  `analysis/results/go23.json`. The 48 compressed seed logs in `go23/` record
  16 conditions each. Eighty trajectories repeat the five historical arms.
  The new seeds, 23001 through 23063 in steps of two, randomize the queried
  positions. No game outcomes enter this comparison.
* `go23_bridge.json` and the 32 logs in `go23_bridge/` report a subsequent
  paired intervention on those same new seeds. Four arms reuse their complete
  runs from `go23/`. The two alternative teaching schedules add 256 fits.
  Only the first two phases change. Monitoring and test panels remain complete.
  The command `python3 audit_go23.py` checks the archived predictions against
  the counts, recomputes joint success from all checkpoint grades and rebuilds
  both sets of summary statistics and paired intervals.
* `artifact/results/` contains several separate kinds of measurements. The files
  prefixed `cube_` cover full-domain replay and functional folding on historical
  trajectories. The files `anchor_control.json` and `precision.json` cover anchor
  augmentation and single-store perturbations. The files prefixed `teaching_`
  and `capacity` include the local study plans for two independent sign-stream
  diagnostics, individual results and aggregates. These diagnostics use no
  games. Compressed .json.gz files hold one JSON document. Each line of
  `capacity_seed.jsonl` holds one record.

## Targeted review experiments on cohort IV

The follow-up in `analysis/go24_plan.md` reuses the 32 cohort-IV seeds.
It is exploratory. The pairings use the same order, prior examples and exams
across all policies within each stream. No new games enter the analysis.
Run the following from the extracted root to use the supplied logs without
training again. The historical checks and synthetic constructions read and
write files in `artifact/results/`. Cohort-IV analyses use `analysis/results/`.

~~~sh
export PYTHONPATH=.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 artifact/staircase.py
python3 artifact/old_stairs.py
python3 artifact/capacity.py --from-results
python3 analysis/go24_report.py
python3 analysis/go24_cube.py --summarize
python3 analysis/go24_features.py
~~~

* `staircase.json` contains all 65 integer witnesses over 4,096 canonical
  inputs and one example outside the affine class. Enumeration verifies
  attainability. The upper bound itself follows from the paper's proof.
  `old_stairs.json` independently reconstructs A and D scores from archived
  weights in `cube_records.json.gz`. Eligibility requires unit retention,
  a product target on D and the same route on A and D. The trace contains
  2,656 checkpoints from cohorts I–III with 2,048 test pairs per axis.
* `capacity.py --from-results` checks 2,048 fits against `capacity.json`
  and redraws the capacity figure. The late-query records cover every word
  in each binary cube, including training words. Per-position accuracy,
  fraction of words with all bits correct, and fraction of fits with no
  errors answer different questions. The whole-word analysis was added
  after fitting. Only the late-query fits evaluate all bits in one model.
* `go24/<seed>.json.gz` stores the two new architecture cells for split
  and independent teaching (128 fits), all six neural policies for balanced
  teaching, single-key interventions, cumulative correlation and the
  first-D decision diagnostic. Entries with `source` refer to the same seed
  in `go23/` or `go23_bridge/`. Keep these three directories together.
  A forced path is saved only when the intervention changes the selected
  candidate and its non-current checks pass. The fork record distinguishes
  blocked cases from runs already admitting growth.
  The additional fitted neural paths comprise 128 architectural controls,
  192 balanced paths, 128 single-key interventions and 170 changed forks.
  The 128 correlation runs are separate from these fits.
* `go24_report.py` aggregates the three sets of logs in `go24.json`.
  The four dynamic policies cross private/shared memory with mixed/uncoupled
  scores. The two additional neural policies are growth alone and fixed
  routes. The correlation control uses the behavioral criteria without the
  neural anchor test. Under balanced separation each first C and D phase
  uses its original 64 rows exactly once. Each window contains one member
  from each of 16 quartets and four instances of each intervention cell.
  In `summary`, hits and joint passes are totals across seeds, while
  online accuracy, the old minimum, labels, terms and parameters are means.
  In `paired_pp`, differences are in percentage points with 10,000 paired
  resamples stratified by order. In `overlap_rows`, the two entries are
  exam matches against prior plus teaching, then against prior plus teaching
  and all exposed monitors. Each entry has 32 x 512 exam rows as denominator.
  In `forks`, the intervention policy uses the original outcomes for all
  streams with no change. This preserves the paired denominator of 32.
* `go24_cube.py` evaluates saved trajectories on the 4,096 canonical sign
  patterns at unit retention. Its outputs are `go24_cube.json` and
  `go24_cube_records.json.gz`. These are supplementary domain checks.
  The held-out exams remain the source of the main joint outcomes.
  In the cube summary, `forced` counts changed forks only. The separate
  `forced_policy` block includes all 32 streams per schedule, retaining
  original outcomes for unchanged cases.
  To recompute all counts from the archived model parameters, run
  `python3 analysis/go24_cube.py` without `--summarize`.
* `go24_features.py` applies post-hoc weight masks to the first D growth
  candidate from the deployed path or its paired fork. It rescores all four panels, checks that
  the old panels are identical and repeats the original selection. The file
  `go24_features.json` records the masked hit, pair and loss checks, including
  the two panel-wise loss reductions for each candidate. No masked predictions replace committed actions
  or govern subsequent training.

To regenerate the review trajectories from the included Go23 and bridge
logs, run `python3 experiments/go24_review.py --workers 3`, then the three Go24
analysis programs without flags. For one example use `--workers 1 --seed 23001`.
The aggregate analyses expect all 32 logs. For a rebuild from seeds,
regenerate Go23 first, then its bridge and then Go24 as shown below.

## Reproducing the journal figures

The following optional commands expect Matplotlib (tested with 3.10.7) and
pdfLaTeX with TikZ, standalone, Helvetica and Times fonts. All paths are
relative to the extracted root. Figure data are supplied as CSV and JSON.
The two vector diagrams and the admission chart consume numbers written by
network_trace.py. It checks the four logits against the trained student.
The gradients in check_jacobian.json use an independent sequential decoder.

~~~sh
export PYTHONPATH=.
python3 figures/plot_quartet.py
python3 figures/network_trace.py
python3 figures/plot_evidence.py
python3 figures/plot_projection.py
python3 figures/plot_delay.py
python3 figures/plot_bridge.py
python3 figures/plot_bound.py
python3 artifact/capacity.py --from-results
python3 artifact/cube_audit.py --plot
python3 -c 'import json, pathlib, artifact.teaching as t; t.plot(json.loads(pathlib.Path("artifact/results/teaching_summary.json").read_text()))'
for name in network cell admission; do
    pdflatex -halt-on-error -output-directory=figures "figures/$name.tex"
done
~~~

The board and network plots show one seed and one quartet. The counts on the
admission chart show the first C and D decisions of that seed. evidence.csv
contains all data seeds, with old-task accuracy at each of 33 checkpoints.
projection.json records the step geometry and anchor slacks for seed 10301.
delay.csv holds the geometric minima and per-seed probe summaries. None of
these diagnostic reruns are included in the fitted trajectory count.

## Evidence map

* `learner/studies/` contains the history sampler, recurrent model, admission
  logic and game harness. `learner/go.py` implements the rules. The extracted
  helper modules supply the finite projection, common move proposals and file I/O.
* `analysis/results/go22/` and `go22_summary.json` contain cohort I.
  The `go22_followup/` and `go22_followup.json` files cover cohort II.
  The `go22_polarity/` and `go22_polarity.json` files cover cohort III.
  The post-hoc comparator runs in that last directory have a separate
  `go22_shared.json` summary. Their combined reference arm is counted once.
* The hybrid arms are growth without reversal (`expand`), a single score with
  reversal (`sign`), both choices (`combined`), one memory with additional
  readouts (`shared`) and uncoupled experts (`isolated`). Results in
  `paper_audit.json` include per-seed data for these five arms and the
  fixed and adaptive conflict controls. Rates in the run records are fractions.
  Paired differences and their descriptive t intervals are in percentage points.
* `go22_geometry.json`, `go22_visits.json`, `go22_recall.json` and
  `go22_conflict.json` contain geometry checks, independent readout probes,
  counterfactual return trials and additional interference controls.
* `identifiability.py` tests a direct signed-correlation rule and the scalar
  threshold restriction in the third cohort. Its results are recorded in
  `identifiability.json` and are separate from the training totals.
* `seven.py` enumerates the fixed-encoder construction for all 128 seven-sign
  histories. The optimum for the zero-offset state is 96/128. Combining two
  states gives 128/128. The separate capacity experiment also tests a single
  state at a different angle for which the first sign is recoverable.
  This is a mathematical check, separate from the fitted conditions.
* In the original dynamic controller each phase contains four 16-row teaching
  windows. Four 16-row admission panels follow its first teaching window.
  Prequential accuracy is
  calculated from the incumbent's recorded predictions. Panel labels never
  enter this numerator. The same original predictions and labels can be found
  in each receipt under `pre.reuse` and `labels`.
* Game records include moves, queried actions, the opening index, side, winner,
  paid labels and update history. Each game uses at most four binary opening
  queries. Subsequent decisions follow a common heuristic.

## Full regeneration

These commands rebuild the data, write local checkpoints, replace the JSON
records, and recompute all diagnostics. They are more expensive than the quick
checks. Use a separate extracted copy to retain the original recordings.
Use only checkpoints created in that copy. The helper reads Python objects from
locally generated checkpoints. No checkpoint files are included in the archive.

~~~sh
export PYTHONPATH=.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 analysis/go22_geometry.py
python3 experiments/go22_functions.py --stage all --workers 6
python3 analysis/go22_summary.py
python3 analysis/go22_visits.py
python3 analysis/go22_recall.py
python3 analysis/go22_conflict.py --workers 4
python3 experiments/go22_interference.py --workers 6
python3 analysis/go22_followup.py
python3 experiments/go22_polarity.py --workers 6
python3 analysis/go22_shared.py --workers 6
python3 analysis/go22_verify.py --workers 6
python3 audit_paper.py --output recount.json
python3 experiments/go23_expansion.py --workers 4
python3 experiments/go23_bridge.py --workers 4
python3 audit_go23.py
python3 experiments/go24_review.py --workers 3
python3 analysis/go24_report.py
python3 analysis/go24_cube.py
python3 analysis/go24_features.py
python3 artifact/teaching.py
python3 artifact/capacity.py
python3 artifact/cube_audit.py --workers 4
python3 artifact/staircase.py
python3 artifact/old_stairs.py
python3 artifact/anchor_control.py
python3 artifact/precision.py
~~~

## License and scope

The original experiment and analysis software is available under the MIT
License in the accompanying LICENSE file. The license covers the software.
The manuscript, figures and experimental records are separate research
materials. Third-party dependencies retain their own licenses.
"""


def excerpt(source: str, names: set[str]) -> str:
    """Copy the selected top-level definitions verbatim, including decorators."""
    code = Path(source).read_text(encoding="utf8")
    lines = code.splitlines()
    selected = []
    found = set()
    for item in ast.parse(code).body:
        if isinstance(item, ast.FunctionDef):
            name = item.name
            start = min([item.lineno] + [d.lineno for d in item.decorator_list])
        elif isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name):
            name, start = item.targets[0].id, item.lineno
        else:
            continue
        if name in names:
            selected.append("\n".join(lines[start - 1:item.end_lineno]))
            found.add(name)
    if found != names:
        raise ValueError(f"Unexpected source definitions in {source}")
    return "\n\n\n".join(selected) + "\n"


def audit_go23() -> None:
    """Recount pre-update hits and rebuild the routing and teaching summaries."""
    import gzip
    import json

    from experiments import go23_bridge as bridge
    from experiments import go23_expansion as study

    def verify(run: dict, arm: str, order: str) -> None:
        width = 8 if arm == "fixed_extra" else 4
        grades, steps, logged = run["grades"], run["decisions"], run["result"]
        assert len(steps) == 8*width and len(grades) == len(steps)+1
        totals = [0, 0]
        for i, step in enumerate(steps):
            pred, target = step["pre"]["reuse"], step["labels"]
            assert len(pred) == len(target) == 16
            totals[int(i % width >= 4)] += sum(x == y for x, y in zip(pred, target))
        assert totals == [logged["hits"], logged["extra"]]
        assert sum(s["terms"] for s in steps) == logged["cost"]
        normal_bytes = steps[0]["steps"]["reuse"]["step"]["normal_bytes"]
        assert normal_bytes == 16*8*len(run["vectors"][0])
        path = [min(g[k]["accuracy"] for k in "AB") for g in grades]
        assert logged["accuracy_path"] == path and logged["old"] == min(path)
        ok = all(study.passed(grades[0][k]) for k in "AB")
        retained = all(g[k]["accuracy"] >= max(.8, grades[0][k]["accuracy"]-.05)
                       for k in "AB" for g in grades)
        assert (ok, retained) == (logged["qualified"], logged["retained"])
        for k in "CD":
            first, second = order.index(k)*width, order.rindex(k)*width
            passed = [study.passed(g[k]) for g in grades]
            learned = next((16*j for j in range(5) if passed[first+j]), None)
            skill = logged["skill"][k]
            assert (learned, passed[first+1]) == (skill["learn"], skill["first_window"])
            assert (passed[second], passed[-1]) == (skill["returned"], skill["final"])
            ok = ok and learned is not None and passed[second] and passed[-1]
        assert logged["joint"] == (ok and retained)

    rows, controls = [], []
    for seed in study.SEEDS:
        with gzip.open(study.OUT / f"{seed}.json.gz", "rt") as source:
            data = json.load(source)
        assert data["seed"] == seed and set(data["runs"]) == set(study.ARMS)
        meta = {k: data[k] for k in ("seed", "order", "rule")}
        for arm, run in data["runs"].items():
            verify(run, arm, meta["order"])
        counts = {arm: run["result"] for arm, run in data["runs"].items()}
        rows.append(dict(**meta, dictionary=data["dictionary"], arms=counts))
        if seed not in bridge.SEEDS:
            continue
        with gzip.open(bridge.OUT / f"{seed}.json.gz", "rt") as source:
            control = json.load(source)
        assert all(meta[k] == control[k] for k in meta)
        reference = control["runs"]["complete"]
        assert reference == dict(source=f"go23/{seed}.json.gz", arms=list(bridge.ARMS))
        results = {}
        for mode in bridge.MODES:
            runs = data["runs"] if mode == "complete" else control["runs"][mode]
            if mode != "complete":
                for arm, run in runs.items():
                    verify(run, arm, meta["order"])
            results[mode] = {a: bridge.record(runs[a]) for a in bridge.ARMS}
        layouts = [item for k in "CD" for item in control["inputs"]["independent"][k]["layouts"]]
        controls.append(dict(**meta, results=results, new_layouts=layouts))
    derived = dict(historical=study.summary(rows[:16]), fresh=study.summary(rows[16:]), streams=rows)
    assert derived == json.loads(study.OUT.with_suffix(".json").read_text())
    assert bridge.summarize(controls) == json.loads(bridge.OUT.with_suffix(".json").read_text())
    print("Verified", len(rows), "routing streams and", len(controls), "paired teaching controls")


def contents(*, blind: bool = False) -> dict[str, bytes]:
    """Preserve the experiment layout and omit public attribution for private review."""
    description = README
    if blind:
        description = README.split("## License and scope")[0] + (
            "## Review copy\n\nThe public distribution contains the software license and attribution.\n"
        )
    files = {
        "README.md": description.encode(),
        "requirements.txt": b"torch==2.8.0\nnumpy==2.2.6\nmatplotlib==3.10.7\n",
        "audit_go23.py": (inspect.getsource(audit_go23) +
                          '\n\nif __name__ == "__main__":\n    audit_go23()\n').encode(),
        "audit_paper.py": (HERE / "audit_paper.py").read_bytes(),
        "paper_audit.json": (HERE / "paper_audit.json").read_bytes(),
    }
    for name in ("analysis/go23_plan.md", "analysis/go24_plan.md", "analysis/go24_report.py",
                 "analysis/go24_cube.py", "analysis/go24_features.py",
                 "experiments/go24_review.py", "test_go24_review.py"):
        files[name] = Path(name).read_bytes().replace(b"from mqr.", b"from learner.")
    for folder in ("analysis", "experiments", "learner", "learner/studies", "artifact"):
        files[f"{folder}/__init__.py"] = b""
    for name in ("anchor_control.py", "capacity.py", "cube_audit.py", "precision.py",
                 "teaching.py", "staircase.py", "old_stairs.py"):
        files[f"artifact/{name}"] = (HERE / name).read_bytes().replace(b"from mqr.", b"from learner.")
    for name in ("anchor_control.json", "capacity.json", "capacity_plan.txt", "capacity_seed.jsonl",
                 "cube_records.json.gz", "cube_summary.json", "precision.json", "teaching_plan.md",
                 "teaching_runs.json", "teaching_streams.json", "teaching_summary.json",
                 "staircase.json", "old_stairs.json"):
        files[f"artifact/results/{name}"] = (HERE / "results" / name).read_bytes()
    for name in ("identifiability.py", "identifiability.json", "seven.py",
                 "check_jacobian.py", "check_jacobian.json"):
        files[name] = (HERE / name).read_bytes()
    for name in ("plot_projection.py", "projection.json", "plot_quartet.py", "plot_evidence.py", "plot_delay.py", "network_trace.py",
                 "plot_bridge.py", "plot_bound.py", "network.tex", "cell.tex", "admission.tex",
                 "plate.tex", "trace.tex",
                 "quartet.csv", "evidence.csv", "delay.csv", "network_trace.json"):
        src = HERE.parent / "figures" / name
        files[f"figures/{name}"] = src.read_bytes().replace(b"from mqr.", b"from learner.")
    for pattern in ("analysis/go22*.py", "experiments/go22*.py", "experiments/go23_expansion.py",
                    "experiments/go23_bridge.py", "mqr/studies/go22*.py", "test_go22*.py", "test_go23_expansion.py"):
        for src in Path(".").glob(pattern):
            path = src.as_posix().replace("mqr/", "learner/")
            files[path] = src.read_bytes().replace(b"from mqr.", b"from learner.")
    rules = Path("mqr/go.py").read_text(encoding="utf8")
    if "\ndef format_go_prompt(" not in rules:
        raise ValueError("Game helper boundaries changed")
    files["learner/go.py"] = (rules.split("\ndef format_go_prompt(")[0].rstrip() + "\n").encode()
    helpers = [
        ("mqr/go_cone.py", "learner/go_cone.py", "from typing import Any, Dict, Tuple\n\nimport torch",
         {"project_halfspaces"}),
        ("experiments/go17_growth.py", "experiments/go17_growth.py",
         "import json\nimport os\nfrom pathlib import Path\n\nimport torch", {"save", "restore"}),
        ("mqr/studies/go17_arena.py", "learner/studies/go17_arena.py",
         "from learner.go import DefensiveGoTeacher, GoBoard, HeuristicGoTeacher",
         {"TEACHERS", "NEIGHBORS", "options"}),
    ]
    for source, path, imports, names in helpers:
        code = "from __future__ import annotations\n\n" + imports + "\n\n\n" + excerpt(source, names)
        files[path] = code.encode()
    for pattern in ("analysis/results/go22*.json", "analysis/results/go22*/*.json"):
        for src in Path(".").glob(pattern):
            files[src.as_posix()] = src.read_bytes()
    for study, seeds in (("go23", (*range(10401, 10432, 2), *range(23001, 23064, 2))),
                         ("go23_bridge", range(23001, 23064, 2)),
                         ("go24", range(23001, 23064, 2))):
        root = Path("analysis/results") / study
        files[f"{root}.json"] = root.with_suffix(".json").read_bytes()
        for seed in seeds:
            src = root / f"{seed}.json.gz"
            files[src.as_posix()] = src.read_bytes()
    for name in ("analysis/results/go24_cube.json", "analysis/results/go24_cube_records.json.gz",
                 "analysis/results/go24_features.json"):
        files[name] = Path(name).read_bytes()
    if not blind:
        files["LICENSE"] = (HERE.parents[2] / "LICENSE").read_bytes()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(files[k]).hexdigest()}  {k}\n" for k in sorted(files)
    ).encode()
    return files


def build(path: Path, *, blind: bool = False) -> None:
    files = contents(blind=blind)
    # Fail closed on paths, contact information, project identifiers and URLs.
    forbidden = re.compile(
        r"(?:[/\\](?:home|Users|tmp|private)[/\\]|\b[A-Za-z]:\\|https?://|github|"
        r"(?<=[\w.+-])@[\w-]+\.[a-z]+|\bmqr\b|quantum|möbius|mobius)", re.I)
    for name, payload in files.items():
        if name.endswith(".gz") and payload[3:8] != bytes(5):
            raise ValueError(f"Unexpected gzip metadata in {name}")
        text = (gzip.decompress(payload) if name.endswith(".gz") else payload).decode("utf8")
        if forbidden.search(name) or forbidden.search(text):
            raise ValueError(f"Possible identifier in {name}")
        if name.endswith(".py"):
            ast.parse(text)
        elif name.endswith((".json", ".json.gz")):
            json.loads(text)
        elif name.endswith(".jsonl"):
            for record in text.splitlines():
                json.loads(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=9) as output:
        for name in sorted(files):
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            output.writestr(entry, files[name], compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(path) as output:
        if output.testzip() is not None:
            raise ValueError("Archive integrity check failed")
    print(len(files), "files,", path.stat().st_size, "compressed bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--blind", action="store_true", help="Prepare an author-free review copy.")
    args = parser.parse_args()
    build(args.destination, blind=args.blind)
