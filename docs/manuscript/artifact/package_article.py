"""Package built PDFs and sources. Run after bash build.sh journal and bundle.py."""
from __future__ import annotations

import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PLATES = ("quartet", "network", "cell", "admission", "bound", "bridge", "teaching",
          "capacity", "cube", "evidence", "trajectories", "projection", "delay")
DATA = ("quartet.csv", "network_trace.json", "evidence.csv", "projection.json", "delay.csv")
COMMON = ("references.bib", "build.sh")
JOURNAL = ("elsarticle.cls", "journal-blind.tex", "journal/article.tex", "journal/staircase.tex", "journal/interventions.tex", "journal/audits.tex",
           "journal/problem.tex", "journal/theory.tex", "journal/protocol.tex",
           "journal/results.tex", "journal/discussion.tex", "journal/details.tex",
           "journal/forward.tex", "journal/derivation.tex", "elsarticle-num.bst",
           "journal/endmatter.tex", "journal/style.tex", "journal/captions.tex",
           "journal/caption-sheet.tex", "figures/trace.tex", "figures/plate.tex",
           "figures/network.tex", "figures/cell.tex", "figures/admission.tex")
NAMED = ("journal.tex", "journal/public-code.tex", "journal/software.bib", "journal/title-page.tex", "journal/author.tex")


def write_archive(name: str, mapping: dict[str, str], instructions: str = "") -> None:
    """Explicit allowlists keep title pages and author metadata out of review files."""
    path = ROOT / name
    contents = {dst: (ROOT / src).read_bytes() for dst, src in mapping.items()}
    if instructions:
        contents["README.txt"] = instructions.encode()
    if name != "journal-source.zip":
        private = (ROOT / "journal/author.tex").read_text()
        fields = re.findall(r"\\newcommand\{\\Author\w+\}\{([^}]+)\}", private)
        assert len(fields) == 3
        fields.append("snow-wind-001")
        for key, src in contents.items():
            assert all(s.lower().encode() not in src.lower() for s in fields), key
    with ZipFile(path, "w") as out:
        for entry, data in sorted(contents.items()):
            meta = ZipInfo(entry, date_time=(1980, 1, 1, 0, 0, 0))
            meta.create_system = 3
            meta.external_attr = (0o100755 if entry == "build.sh" else 0o100644) << 16
            out.writestr(meta, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(path) as out:
        assert out.testzip() is None
    print(path.name, len(contents), path.stat().st_size)


def package() -> None:
    """Produce separate conference, journal, blinded and numbered artwork archives."""
    conf = COMMON + ("paper.tex", "appendix.tex", "neurips_2026.sty", "checklist.tex", "figures/decision.tex",
                     "figures/evidence.pdf", "figures/trajectories.pdf")
    if all((ROOT / n).is_file() for n in conf):
        write_archive("source.zip", {n: n for n in conf}, "Run bash build.sh to build paper.pdf.\n")
    for blind in (True, False):
        files = COMMON + JOURNAL + tuple(f"figures/{stem}.pdf" for stem in PLATES)
        if not blind:
            files += NAMED
        main = "journal-blind" if blind else "journal"
        target = "blind" if blind else "journal"
        readme = (f"Compile {main}.tex with pdfLaTeX, BibTeX and two further pdfLaTeX passes, or run bash build.sh {target}.\n"
                  "Select the indicated master file when using an online LaTeX editor.\n"
                  "The numbered style and editable BibTeX database are included.\n"
                  "The elsarticle class and numbered bibliography style are distributed under LPPL 1.3 or later.\n"
                  "Full distribution available from https://ctan.org/pkg/elsarticle.\n"
                  "All vector figures and trace tables are included. See the separate\n"
                  "reproducibility supplement for generation scripts, raw results and tests.\n")
        write_archive(f"{main}-source.zip", {n: n for n in files}, readme)
    labels = [str(n) for n in range(1, 10)] + [f"D.{n}" for n in range(1, 5)]
    fig_map = {f"Fig{i}.pdf": f"figures/{s}.pdf" for i, s in zip(labels, PLATES, strict=True)}
    fig_map["Captions.pdf"] = "journal/caption-sheet.pdf"
    fig_map.update({f"data/{name}": f"figures/{name}" for name in DATA})
    fig_map.update({f"data/{name}.json": f"artifact/results/{name}.json"
                    for name in ("cube_summary", "capacity", "teaching_summary", "staircase", "old_stairs")})
    fig_map.update({f"data/{name}.json": f"../../analysis/results/{name}.json"
                    for name in ("go23", "go24", "go24_features", "go24_cube")})
    write_archive("artwork.zip", fig_map, (
        "Figure data in article order\n\n1  quartet.csv\n2-4  network_trace.json\n"
        "5  go23.json, cube_summary.json, staircase.json and old_stairs.json\n6  go24.json, go24_cube.json and go24_features.json\n"
        "7  teaching_summary.json\n8  capacity.json\n9  cube_summary.json\n"
        "D.1-D.2  evidence.csv\nD.3  projection.json\nD.4  delay.csv\n\n"
        "Use the supplied vector PDFs for production. The caption sheet and data are separate.\n"
        "All inputs and programs for replotting are provided in the reproducibility supplement.\n"
    ))


if __name__ == "__main__":
    package()
