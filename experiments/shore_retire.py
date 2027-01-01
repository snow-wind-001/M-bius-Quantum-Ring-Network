"""E19. Compile the frozen compose student to an eight-move FIFO and finite policy."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from experiments import shore_study as study
from mqr.studies.keel_agent import distances
from mqr.studies.shore_agent import Student

OUT = study.DATA / "shore_retire.json"


def encode(row: np.ndarray) -> bytes:
    """Pack actions and off-audit request bits for all 256 ordered ballots."""
    codes = bytearray(64)
    for vote in range(256):
        options = np.array([(vote >> i) & 1 for i in range(8)], dtype=np.int16)
        p = round(float(row @ options), 10)
        kind = int(p > .5) | (int(.04 < p < .96) << 1)
        codes[vote // 4] |= kind << (2 * (vote % 4))
    for lag in range(8):
        if all((codes[v // 4] >> (2 * (v % 4))) & 3 == (v >> lag) & 1 for v in range(256)):
            return bytes([lag])
    return bytes(codes)


@dataclass(frozen=True)
class Policy:
    """One bit per row selects address vs dense block. No parameter arrays."""
    names: tuple[str, ...]
    dense: int
    blocks: bytes

    def decide(self, row: int, vote: int, audit: bool) -> tuple[int, bool]:
        if not 0 <= row < 8 * len(self.names) or not 0 <= vote < 256:
            raise ValueError("Out-of-range lookup")
        pos = row + 63 * (self.dense & ((1 << row) - 1)).bit_count()
        if (self.dense >> row) & 1:
            code = self.blocks[pos + vote // 4] >> (2 * (vote % 4))
            return code & 1, audit or bool(code & 2)
        return (vote >> self.blocks[pos]) & 1, audit

    def pack(self) -> bytes:
        """Count, length-prefixed UTF-8 names, bitmap, then row blocks."""
        names = [name.encode() for name in self.names]
        return (bytes([len(names)]) + b"".join(bytes([len(s)]) + s for s in names)
                + self.dense.to_bytes(len(names), "little") + self.blocks)


class Offline:
    """Frozen decisions only. Each completed call advances one review phase."""
    def __init__(self, policy: Policy, phases: bytes):
        self.policy = policy
        self.phase = bytearray(phases)
        self.clear_board()

    def pack(self) -> bytes:
        return self.policy.pack() + bytes(self.phase) + bytes(self.fifo)

    @classmethod
    def restore(cls, blob: bytes, approved_sha256: str) -> Offline:
        """Load a previously verified artifact against its separately trusted digest."""
        if not blob or sha256(blob).hexdigest() != approved_sha256:
            raise ValueError("Unapproved snapshot")
        n = blob[0]
        names = []
        pos = 1
        for _ in range(n):
            end = pos + 1 + blob[pos]
            names.append(blob[pos + 1:end].decode())
            pos = end
        dense = int.from_bytes(blob[pos:pos + n], "little")
        start = pos + n
        end = start + n * 8 + 63 * dense.bit_count()
        if len(blob) != end + n * 8 + 8 or not n or len(set(names)) != n:
            raise ValueError("Malformed snapshot")
        result = cls(Policy(tuple(names), dense, blob[start:end]), blob[end:-8])
        result.fifo[:] = blob[-8:]
        return result

    def clear_board(self) -> None:
        self.fifo = bytearray(8)

    def observe(self, point: int) -> None:
        if type(point) is not int or not 0 <= point <= 100:
            raise ValueError("Bad move")
        self.fifo[1:] = self.fifo[:-1]
        self.fifo[0] = 0 if point == 100 else point + 1

    def offer(self, name: str, index: int, far: bool, pair: tuple[int, int]) -> tuple[int, bool]:
        if type(index) is not int or not 0 <= index < 8 or type(far) is not bool:
            raise ValueError("Invalid request")
        row = self.policy.names.index(name) * 8 + index
        seen, mask = distances(self.fifo, pair)
        if seen != 65535:
            raise ValueError("Eight moves required")
        vote = sum(((mask >> (2 * i + far)) & 1) << i for i in range(8))
        result = self.policy.decide(row, vote, self.phase[row] == 0)
        self.phase[row] = (self.phase[row] + 1) % 8
        return result


def verify(student: Student, policy: Policy) -> int:
    """Exhaust both distance directions and review flags against the real Student.offer."""
    if student.mode != "compose" or student.pending is not None or policy.names != tuple(student.names):
        raise ValueError("Snapshot mismatch")
    probe = deepcopy(student)
    session = Offline(policy, bytes(8 * len(policy.names)))
    checked = 0
    # The points generate all possible menus at the ballot boundary, not legal games.
    pair = (0, 99)
    for word, name in enumerate(policy.names):
        key = probe.names[name]
        probe.activate(name, key)
        for vote in range(256):
            for i in reversed(range(8)):
                point = 98 if (vote >> i) & 1 else 1
                probe.observe(point)
                session.observe(point)
            for index in range(8):
                for far in (False, True):
                    for audit in (False, True):
                        probe.book[name].visits[index] = 0 if audit else 1
                        session.phase[8 * word + index] = 0 if audit else 1
                        original = probe.offer(name, key, index, far, pair)
                        probe.pending = None  # counterfactual, without purchasing or training
                        if session.offer(name, index, far, pair) != (original.choice, original.buy):
                            raise ArithmeticError(f"Mismatch {name} {index} {vote} {far} {audit}")
                        checked += 1
    return checked


def graduate(student: Student) -> tuple[Offline, int]:
    """Release an offline copy only on successful verification. Start on a new board."""
    if not student.names or student.pending is not None or student.mode != "compose":
        raise ValueError("Expected a settled compose student")
    blocks, phases = bytearray(), bytearray()
    dense = 0
    for name in student.names:
        for row, visits in zip(student.read(name), student.book[name].visits, strict=True):
            block = encode(row)
            if len(block) == 64:
                dense |= 1 << len(phases)
            phases.append(int(visits) % 8)
            blocks.extend(block)
    policy = Policy(tuple(student.names), dense, bytes(blocks))
    blob = Offline(policy, bytes(phases)).pack()
    restored = Offline.restore(blob, sha256(blob).hexdigest())
    if restored.policy != policy or restored.phase != phases or any(restored.fifo):
        raise ArithmeticError("Snapshot did not round-trip")
    count = verify(student, restored.policy)
    return restored, count


def without_timers(record: dict) -> dict:
    row = deepcopy(record)
    del row["continuation"]["ms"]
    for unit in row["prefix"] + row["continuation"]["course"]:
        del unit["ms"]
    return row


def run(job: tuple[int, dict]) -> tuple[int, dict]:
    seed, expected = job
    check = study.Check(seed, json.loads(study.TEXT.read_text()))
    models, prefix = study.prefix(check, seed, "compose")
    pupil = models[4]
    tail = study.continuation(pupil, check, seed, 4, "compose")
    actual = json.loads(json.dumps(dict(prefix=prefix, continuation=tail)))
    if without_timers(actual) != without_timers(expected) or len(pupil.names) != 8:
        raise ArithmeticError(f"Archive mismatch {seed}")
    offline, checked = graduate(pupil)
    policy = offline.policy
    blob = policy.pack()
    dense = policy.dense.bit_count()
    state = bytes(offline.phase) + bytes(offline.fifo)
    return seed, dict(checked=checked, dense=dense, address=64 - dense,
                      rows_bytes=len(policy.blocks), policy_bytes=len(blob),
                      runtime_bytes=len(state), total_bytes=len(blob) + len(state),
                      artifact_sha256=sha256(offline.pack()).hexdigest(),
                      training_arrays=pupil.payload(), paid=pupil.paid)


def main() -> None:
    source = json.loads(study.OUT.read_text())
    if source["text"] != study.digest(study.TEXT):
        raise ValueError("Wrong language cache")
    jobs = []
    for seed in study.SEEDS:
        old = source["students"][str(seed)]
        jobs.append((seed, dict(prefix=old["prefix"]["compose"],
                               continuation=old["forks"]["compose"]["compose_4"])))
    with ProcessPoolExecutor(max_workers=3) as pool:
        records = dict(pool.map(run, jobs))
    result = dict(study=study.digest(study.OUT), text=source["text"], students=records,
                  checked=sum(r["checked"] for r in records.values()), mismatches=0)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("students", len(records), "checks", result["checked"])
    for key in ("dense", "address", "rows_bytes", "policy_bytes", "runtime_bytes", "total_bytes"):
        values = [r[key] for r in records.values()]
        print(key, min(values), sum(values) / len(values), max(values))


if __name__ == "__main__":
    main()
