"""Read public TM1 WOZ in memory only. CC BY 4.0. See analysis/prism_real_source.md."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import http.client
import urllib.request

URL = "https://raw.githubusercontent.com/google-research-datasets/Taskmaster/master/TM-1-2019/woz-dialogs.json"
SIZE = 37204053


FINGERPRINT = "cd3bc4e968487315d412c044d30af2bf0a4b33c3ef8b74c589f1e1fa832bf72f"


def download() -> bytes:
    """Read the publisher's fixed byte stream with retries, never using a disk cache."""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(URL, timeout=90) as stream:
                raw = stream.read(SIZE + 1)
            if len(raw) == SIZE and sha256(raw).hexdigest() == FINGERPRINT:
                return raw
        except (OSError, http.client.IncompleteRead):
            if attempt == 2:
                raise
    raise ValueError("Taskmaster source fingerprint mismatch")


def names(turn: dict) -> set[str]:
    """All unique semantic field names assigned to the user utterance."""
    return {a["name"] for s in turn.get("segments", ()) for a in s.get("annotations", ())}


def audit(raw: bytes) -> dict:
    """Report fingerprints and coverage only."""
    a, b = Counter(), Counter()
    dialogs = json.loads(raw)
    for conversation in dialogs:
        seen = set()
        for u in conversation["utterances"]:
            if u["speaker"] == "USER":
                labels = names(u)
                a.update(labels)
                if len(labels) == 1:
                    seen.update(labels)
        b.update(seen)
    return dict(hash=sha256(raw).hexdigest(), size=len(raw), conversations=len(dialogs),
                total=dict(a), single=dict(b))


if __name__ == "__main__":
    print(audit(download()))

FIELDS = (
    ("movie_ticket.num.tickets", "movie_ticket.time.start"),
    ("restaurant_reservation.time.reservation", "restaurant_reservation.location.restaurant"),
    ("uber_lyft.num.people", "uber_lyft.location.from", "uber_lyft.location.to"),
)


def clean(text: str) -> str:
    """Normalize formatting and mask digit sequences, preserving the spoken words."""
    import re
    return " ".join(re.sub(r"\d+", "<n>", text.strip()).split())


def corpus(raw: bytes) -> list:
    """Only immediate assistant/user pairs, neither future turns nor API metadata as inputs."""
    import re
    mapping = {name: (stage, label) for stage, nameset in enumerate(FIELDS)
               for label, name in enumerate(nameset)}
    picked = []
    for dialog in json.loads(raw):
        turns = dialog["utterances"]
        for before, now in zip(turns, turns[1:]):
            if before["speaker"] != "ASSISTANT" or now["speaker"] != "USER":
                continue
            tags = names(now)
            if len(tags) != 1 or next(iter(tags)) not in mapping:
                continue
            a, b = clean(before["text"]), clean(now["text"])
            if not a or not b or max(len(a), len(b)) > 240:
                continue
            key = tuple(" ".join(re.findall(r"\w+", part.lower())) for part in (a, b))
            if not all(key):
                continue
            picked.append((mapping[next(iter(tags))], dialog["conversation_id"], key, a, b))
    return picked


def allocate(records: list, n: int) -> tuple[dict, dict]:
    """One turn per dialogue and one occurrence per normalized previous/current pair."""
    import random
    rng = random.Random(3301)
    buckets = {(s, k): [] for s, fields in enumerate(FIELDS) for k in range(len(fields))}
    for row in records:
        buckets[row[0]].append(row)
    seen, dialogs = set(), set()
    selected = {}
    coverage = {}
    for key in sorted(buckets, key=lambda k: len(buckets[k])):
        bucket = buckets[key]
        rng.shuffle(bucket)
        quota = n * (12 if key[0] < 2 or key[1] == 0 else 6)
        usable = []
        for row in bucket:
            if row[1] in dialogs or row[2] in seen:
                continue
            usable.append(row)
            seen.add(row[2])
            dialogs.add(row[1])
            if len(usable) == quota:
                break
        selected[key] = usable
        coverage[str(key)] = (len(bucket), len(set(r[2] for r in bucket)), len(usable), quota)
    return selected, coverage
