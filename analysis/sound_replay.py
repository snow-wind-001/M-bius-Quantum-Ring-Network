"""Replay all three E18 CPU studies against their immutable JSON archives.

Run with python3 -B -m analysis.sound_replay. Uses only published numeric inputs
and the hash-checked E16 language cache. No model loading or user sessions.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from experiments import sound_confirm, sound_play, sound_route
from experiments.keel_qwen import CACHE as LANGUAGE, OUTPUT as LANGUAGE_INFO


OUT = sound_play.DATA / "sound_replay.json"
STUDIES = {
    "sound_play": (sound_play, ("cyclic", "irregular"), sound_play.MODES, 40),
    "sound_route": (sound_route, sound_route.DOMAINS, sound_route.POLICIES, 40),
    "sound_confirm": (sound_confirm, tuple(f"{style}_{domain}" for style in ("plain", "pressure")
                                          for domain in sound_confirm.DOMAINS), sound_confirm.MODES, 48),
}


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def canonical(data: dict) -> bytes:
    """Represent tuples as JSON arrays, without tolerance or additional exclusions."""
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def rerun(job: tuple[str, str, int]) -> dict:
    study, group, seed = job
    if study == "sound_play":
        result = sound_play.stream((seed, group))
    elif study == "sound_route":
        result = sound_route.run((seed, group))
    elif study == "sound_confirm":
        style, domain = group.split("_", 1)
        result = sound_confirm.trial((seed, style, domain))
    else:
        raise ValueError(study)
    if result[:2] != (seed, group):
        raise AssertionError(f"replay order changed for {study}/{group}/{seed}")
    return result[2]


def normalized(study: str, rows: dict) -> dict:
    """Remove only the top-level per-policy timer in play and route."""
    if set(rows) != set(STUDIES[study][2]):
        raise AssertionError(f"unexpected policy set in {study}")
    clean = {}
    for name, row in rows.items():
        payload = row.copy()
        if study != "sound_confirm":
            del payload["ms"]
        clean[name] = payload
    return clean


def replay(workers: int = 4) -> dict:
    if workers not in range(1, 5):
        raise ValueError("select one to four workers")
    inputs = {LANGUAGE: digest(LANGUAGE), sound_confirm.COUNT: digest(sound_confirm.COUNT)}
    if inputs[LANGUAGE] != json.loads(LANGUAGE_INFO.read_bytes())["cache"]:
        raise ValueError("unexpected language cache")
    counts = json.loads(sound_confirm.COUNT.read_bytes())
    if counts["plan"] != digest(sound_confirm.PLAN):
        raise ValueError("unexpected count task plan")
    records, status, jobs = {}, {}, []
    hashes = {}
    for study, (module, groups, modes, games) in STUDIES.items():
        raw = module.OUT.read_bytes()
        records[study] = archive = json.loads(raw)
        metadata = {"plan": digest(module.PLAN)}
        if study == "sound_confirm":
            metadata["features"] = inputs[sound_confirm.COUNT]
        if set(archive) != set(metadata).union(groups) or any(archive[k] != v for k, v in metadata.items()):
            raise AssertionError(f"unexpected groups or metadata in {study}")
        for group in groups:
            if set(archive[group]) != set(map(str, module.SEEDS)):
                raise AssertionError(f"unexpected population in {study}/{group}")
            jobs.extend((study, group, seed) for seed in module.SEEDS)
        count = len(module.SEEDS) * len(groups) * len(modes)
        status[study] = {
            "archive_sha256": sha256(raw).hexdigest(), "metadata": metadata,
            "seeds": len(module.SEEDS), "groups": list(groups), "policies": len(modes),
            "deployments": count, "games": count * games, "decisions": count * games * 32,
            "ignored": [] if study == "sound_confirm" else ["ms"],
        }
        hashes[study] = sha256()
    mismatches = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (job, fresh) in enumerate(zip(jobs, pool.map(rerun, jobs), strict=True), 1):
            study, group, seed = job
            actual = normalized(study, fresh)
            expected = normalized(study, records[study][group][str(seed)])
            for mode in STUDIES[study][2]:
                if canonical(actual[mode]) != canonical(expected[mode]):
                    mismatches.append([study, group, seed, mode])
            hashes[study].update(canonical({"group": group, "seed": seed, "rows": actual}) + b"\n")
            if i % 32 == 0:
                print(f"{study}/{group} {i}/{len(jobs)}", flush=True)
    for study, (module, _, _, _) in STUDIES.items():
        if (status[study]["archive_sha256"] != digest(module.OUT)
                or status[study]["metadata"]["plan"] != digest(module.PLAN)):
            raise RuntimeError(f"archive or plan changed during replay: {study}")
        status[study]["replayed_rows_sha256"] = hashes[study].hexdigest()
    if any(digest(file) != original for file, original in inputs.items()):
        raise RuntimeError("replay inputs changed during replay")
    return {
        "match": not mismatches, "mismatches": mismatches,
        "language_cache_sha256": inputs[LANGUAGE], "studies": status,
        "totals": {key: sum(row[key] for row in status.values())
                   for key in ("deployments", "games", "decisions")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    result = replay(parser.parse_args().workers)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["match"]:
        raise ArithmeticError(f"mismatches in {len(result['mismatches'])} deployments")
    print(result["totals"])

