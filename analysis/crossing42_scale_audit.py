"""D4 split audit of 3,240 extra training openings, independent of any student."""
from __future__ import annotations

from hashlib import sha256
import json

from analysis.crossing42_panel_audit import INDICES, validate
from analysis.strait41_audit import SPLITS, TIMES, check, isolation, replay
from experiments import crossing42_data as data, crossing42_panel
from experiments import strait41_data, strait41_panel, strait41_return_panel

OUT = data.env.DATA / 'crossing42_scale_audit.json'


def references() -> dict:
    """Reconstruct the first eight and labeled boards of all seven reference splits."""
    splits = {f'e41_{part}': replay(strait41_data.load(part), indices)[:2]
              for part, indices in SPLITS.items()}
    splits['e41_alias'] = replay(strait41_panel.load(), range(3840, 3960))[:2]
    splits['e41_return'] = replay(strait41_return_panel.load(), range(4080, 4200))[:2]
    for part, indices in INDICES.items():
        splits[part] = validate(crossing42_panel.load(part), indices)
    return splits


class Audit:
    """Keep collision witnesses by opening, including starting-versus-labeled matches."""

    def __init__(self, splits: dict):
        self.counts = isolation(splits)
        self.banks = {k: a | b for k, (a, b) in splits.items()}
        self.owners = {}
        self.starts = set()
        self.boards = set()
        self.witnesses = []
        self.shards = {}
        self.rows = self.plies = self.shared = 0

    def register(self, index: int, starts: set, boards: set) -> None:
        """Store offending indices without deleting or modifying any source records."""
        repeated = TIMES[index % 8] == 16
        if len(starts & boards) != int(repeated) or len(boards) != 9-2*int(repeated):
            self.witnesses.append(dict(opening=index, split='within', labeled=len(boards),
                                       shared=len(starts & boards)))
        new = starts | boards
        for name, group in self.banks.items():
            if group & new:
                self.witnesses.append(dict(opening=index, split=name, overlap=len(group & new)))
        for other in sorted({self.owners[key] for key in new if key in self.owners}):
            self.witnesses.append(dict(opening=index, split='scale', previous=other))
        for key in new:
            self.owners.setdefault(key, index)
        self.starts.update(starts)
        self.boards.update(boards)
        self.shared += int(repeated)

    def append(self, start: int, keys: dict) -> None:
        """Check one sealed 40-opening shard in the preset numeric order."""
        check(start == 5000+40*len(self.shards) and start < 8240, 'unexpected shard')
        path = data.PATH / f'{start}.json'
        fingerprint = sha256(path.read_bytes()).hexdigest()
        rows = data.read(start, keys)
        for j in range(40):
            i = start+j
            group = rows[3*j:3*j+3]
            first, labeled, _ = replay(group, range(i, i+1))
            self.register(i, first, labeled)
            if TIMES[i % 8] == 16:
                for row in group[1:]:
                    check(row['ownership'][2] == group[0]['ownership'][2],
                          f'inconsistent repeated opening at {i}')
        check(fingerprint == sha256(path.read_bytes()).hexdigest(), 'changed during replay')
        self.shards[path.name] = fingerprint
        self.rows += len(rows)
        self.plies += sum(len(r['history']) for r in rows)

    def finish(self) -> dict:
        """Only certify a complete run. Keep all findings in case of an overlap."""
        check(self.rows == 9720 and len(self.shards) == 81, 'incomplete scale data')
        for name, digest in self.shards.items():
            check(sha256((data.PATH / name).read_bytes()).hexdigest() == digest, 'changed shard')
        new = self.starts | self.boards
        return dict(reference_counts=self.counts, scale=dict(
            openings=len(self.starts), rows=self.rows, plies=self.plies,
            labeled_snapshots=3*self.rows, distinct_labeled_boards=len(self.boards),
            shared_openings=self.shared, distinct_union=len(new)),
            overlaps={k: len(group & new) for k, group in self.banks.items()},
            witnesses=self.witnesses, sha256=self.shards)


def save(audit: Audit) -> None:
    """Persist findings before enforcing the no-overlap rule."""
    result = audit.finish()
    if OUT.exists():
        check(json.loads(OUT.read_bytes()) == result, 'changed scale audit')
    else:
        with OUT.open('x') as f:
            json.dump(result, f, allow_nan=False, indent=1)
    print(result['scale'], result['overlaps'], result['witnesses'])
    check(not result['witnesses'], 'collision in additional training data')


if __name__ == '__main__':
    run = Audit(references())
    inputs = data.lock()
    for shard in data.STARTS:
        run.append(shard, inputs)
    save(run)
