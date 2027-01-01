"""E27. Independent board oracle, finite-domain reasoning and durable offline teaching."""

from __future__ import annotations

from copy import deepcopy
from itertools import product
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments import buoyant_live as live
from experiments import buoyant_study as study
from mqr.studies.buoyant_agent import (
    ALL,
    DEPTHS,
    MATCH,
    PROGRAMS,
    SIZES,
    Cue,
    Student,
    bits,
    fixed,
    propagate,
    votes,
)
from mqr.studies.buoyant_guard import Grounded


def cue(role: int, index: int, guess: int | None = None) -> Cue:
    """Synthetic orthonormal keys and explicitly controlled, untrained priors."""
    x = np.zeros(1024)
    x[index] = 1.0
    n = SIZES[role]
    p = np.ones(n) / n if guess is None else np.eye(n)[guess]
    return Cue(x, p)


def query(keys: tuple, guess: tuple = (None, None, None)) -> tuple:
    return tuple(cue(i, k, g) for i, (k, g) in enumerate(zip(keys, guess, strict=True)))


def mask(*rules: tuple) -> int:
    return sum(1 << PROGRAMS.index(p) for p in rules)


def protected(s: Student) -> tuple:
    """Include the numerical keys, outputs, inverse and registered symbolic constraints."""
    memory = tuple(tuple(a.tobytes() for a in (m.keys, m.labels, m.inverse, m.dual)) for m in s.mem)
    return (s.index.copy(), s.labels.copy(), s.edges.copy(), s.domain.copy(), memory)


class RuleTests(unittest.TestCase):
    def test_all_programs_against_independent_legal_copy_teacher(self):
        self.assertEqual(PROGRAMS, tuple(product(range(6), range(2), range(4))))
        self.assertEqual(DEPTHS, (1, 2, 16, 32))
        rng = random.Random(78433)
        occurrence = np.zeros((48, 2), int)
        captures = 0
        for _ in range(36):
            b = study.prefix(rng)
            s = Student()
            s.begin(query((0, 1, 2)))
            s.open()
            for p in b.move_history:
                s.push(p)
            for _ in range(3):
                pair = tuple(study.menu(b, rng, 2))
                snapshot = b.board.copy(), b.move_history.copy()
                direct = votes(b.board, pair, s.ring)
                self.assertEqual(votes(b.board, pair[::-1], s.ring), ALL ^ direct)
                for code in range(48):
                    teacher, tied = study.verdict(b, pair, code)
                    occurrence[code, int(tied)] += 1
                    self.assertEqual((direct >> code) & 1, teacher, (pair, code, tied))
                self.assertEqual((b.board, b.move_history), snapshot)
                prev = b.board.count(-1)
                b.play(pair[0])
                captures += prev - b.board.count(-1)
                s.push(pair[0])
                reply = study.menu(b, rng, 1)[0]
                b.play(reply)
                s.push(reply)
        self.assertTrue(np.all(occurrence > 0), occurrence)
        self.assertGreater(captures, 0)

    def test_signed_ring_matches_fifo_after_wrap_and_under_width_changes(self):
        a, q = Student(), Student('fifo')
        for s in (a, q):
            s.begin(query((0, 1, 2)))
            with self.assertRaises(ValueError):
                s.push(42)
        rng = random.Random(2701)
        for level, width in ((3, 32), (0, 8), (2, 16), (1, 8), (3, 32)):
            for s in (a, q):
                s.mask = MATCH[2][level]
                s.open()
                self.assertEqual(s.ring.filled, 0)
                with self.assertRaises(ValueError):
                    s.ring.votes((1, 4))
            self.assertFalse(a.ring.queue)
            self.assertTrue(q.ring.queue)
            self.assertEqual((a.ring.width, q.ring.width), (width, 32))
            history = []
            for j in range(89):
                point = rng.randrange(100)
                history.append(point)
                for s in (a, q):
                    s.push(point)
                if j >= 31:
                    pair = tuple(rng.sample(range(100), 2))
                    short = (1 << (2 * width)) - 1
                    self.assertEqual(a.ring.votes(pair), q.ring.votes(pair) & short)
                    self.assertEqual(
                        [x - 1 for bank in a.ring.banks for x in bank], history[-width:][::-1]
                    )

    def test_play_and_paid_mask_replay_are_identical_under_fifo(self):
        # Independent literal elimination on the full history uses only purchased answers.
        ring, fifo = Grounded(), Grounded('fifo')
        for lesson, rule in enumerate(((0, 0, 0), (3, 1, 2), (5, 0, 3), (0, 1, 1), (0, 0, 0))):
            q = query((rule[0], 8 + rule[1], 16 + rule[2]))
            for s in (ring, fifo):
                s.begin(q)
            self.assertEqual(ring.mask, fifo.mask)
            remaining = set(bits(ring.mask))
            for game in range(2):
                seed = 452005 + 2 * lesson + game
                code = PROGRAMS.index(rule)
                left, *a = study.play(ring, code, seed)
                right, *b = study.play(fifo, code, seed)
                self.assertEqual(a, b)
                self.assertEqual(right.pop('width'), 32)
                self.assertLessEqual(left.pop('width'), 32)
                self.assertEqual(left, right)
                board = study.GoBoard(10)
                for p in left['prefix']:
                    board.play(p)
                for pair, choice, bought, reply, truth, _ in left['events']:
                    if bought:
                        remaining = {
                            i for i in remaining if study.verdict(board, pair, i)[0] == truth
                        }
                    board.play(pair[choice])
                    board.play(reply)
                self.assertIn(code, remaining)
                self.assertEqual(remaining, set(bits(ring.mask)))
            for s in (ring, fifo):
                s.finish()
            self.assertEqual(protected(ring), protected(fifo))
        self.assertEqual(ring.count['paid'], fifo.count['paid'])
        self.assertLess(ring.count['slots'], fifo.count['slots'])

    def test_schedule_never_teaches_reserved_paraphrases(self):
        for seed in (27101, 27119, 27801):
            train, held = study.schedule(seed)
            self.assertEqual((len(train), len(held)), (60, 96))
            self.assertEqual(sum(t.kind == 'return' for t in train), 12)
            self.assertEqual({t.code for t in held}, set(range(48)))
            self.assertEqual({t.code for t in train if t.kind != 'return'}, set(range(48)))
            self.assertTrue(
                {x for t in train for x in t.text}.isdisjoint(x for t in held for x in t.text)
            )
            for row in train + held:
                self.assertEqual(live.reference(list(row.text)), row.code)

    def test_confidence_audit_is_not_free_feedback(self):
        s = Student()
        s.begin(query((0, 1, 2), (0, 0, 0)))
        rng = random.Random(15774)
        b = study.prefix(rng)
        s.open()
        for point in b.move_history:
            s.push(point)
        # Pick a reproducible high-confidence disagreement to exercise the 4th audit.
        for _ in range(80):
            pair = tuple(study.menu(b, rng, 2))
            ballot = votes(b.board, pair, s.ring)
            p = sum(s.prior[j] for j in bits(ballot))
            if ballot not in (0, ALL) and min(p, 1.0 - p) < 0.04:
                break
        else:
            self.fail('Expected a high-confidence disagreement')
        with self.assertRaises(ValueError):
            s.settle(True)
        for j in range(4):
            choice, buy = s.offer(b.board.copy(), pair)
            self.assertEqual(buy, j == 3)
            with self.assertRaises(ValueError):
                s.offer(b.board.copy(), pair)
            with self.assertRaises(ValueError):
                s.finish()
            with self.assertRaises(ValueError):
                s.settle(1 if buy else True)
            self.assertEqual(s.mask, ALL)
            if buy:
                s.settle(False)
            else:
                s.settle(None)
        self.assertEqual(s.n, 1)
        self.assertEqual(s.count['audited'], 1)
        self.assertEqual(s.mask, ballot if not choice else ALL ^ ballot)
        self.assertEqual(s.offer(b.board.copy(), pair), (1 - choice, False))
        s.settle(None)
        s.finish()
        self.assertEqual(s.count['paid'], 1)


class DomainTests(unittest.TestCase):
    def test_back_propagation_fixed_point_and_contradiction(self):
        # x=y, y=z, then z=1. Reverse ordering of the edges must reach the same closure.
        links = {
            (0, 1, 2): mask((0, 0, 0), (1, 1, 0)),
            (3, 1, 4): mask((0, 0, 0), (0, 1, 1)),
            (5, 6, 4): mask((1, 0, 1)),
        }
        raw = [ALL] * 7
        d, passes = propagate(raw, links)
        self.assertEqual(raw, [ALL] * 7)
        self.assertGreater(passes, 1)
        self.assertLessEqual(passes, 1 + sum(n - 1 for n in (6, 2, 4, 6, 4, 6, 2)))
        self.assertEqual(
            [fixed(u, i) for i, u in zip((0, 1, 2, 0, 2, 0, 1), d)], [1, 1, 0, 0, 1, 1, 0]
        )
        self.assertEqual(propagate(d, links), (d, 1))
        self.assertEqual(propagate(raw, dict(reversed(list(links.items()))))[0], d)
        with self.assertRaises(ValueError):
            propagate(raw, links | {(0, 6, 2): mask((0, 0, 0))})
        self.assertEqual(raw, [ALL] * 7)

    def test_arc_consistency_does_not_claim_global_satisfiability(self):
        # Odd parity cycle x=y, y=z, x!=z. Every unary projection has both values.
        links = {
            (0, 1, 2): mask((0, 0, 0), (1, 1, 0)),
            (3, 1, 4): mask((0, 0, 0), (0, 1, 1)),
            (0, 5, 4): mask((0, 0, 1), (1, 0, 0)),
        }
        d, _ = propagate([ALL] * 6, links)
        self.assertTrue(all(fixed(d[i], role) is None for i, role in ((0, 0), (1, 1), (4, 2))))
        assignments = product(range(2), repeat=6)
        self.assertFalse(
            any(
                all(raw & mask(tuple(values[i] for i in edge)) for edge, raw in links.items())
                for values in assignments
            )
        )

    def test_reject_conflicting_lesson_without_changes_to_existing_memory(self):
        s = Grounded()
        # Inject finalists at the boundary to isolate the commit from board sampling.
        for keys, support in (
            ((0, 1, 2), mask((0, 0, 0), (1, 1, 0))),
            ((3, 1, 4), mask((0, 0, 0), (0, 1, 1))),
        ):
            s.begin(query(keys))
            s.mask, s.n = support, 1
            s.finish()
        self.assertEqual(len(s.labels), 2)
        self.assertEqual(len(s.edges), 2)
        s.begin(query((0, 5, 4)))
        saved = protected(s)
        s.mask, s.n = mask((1, 0, 0)), 1
        s.finish()
        self.assertEqual(s.count['rejected'], 1)
        self.assertEqual(protected(s), saved)
        # The compatible alternative resolves x and z, including y from the first lesson.
        s.begin(query((0, 5, 4)))
        s.mask, s.n = mask((1, 0, 1)), 1
        s.finish()
        self.assertEqual(len(s.labels), 6)
        self.assertEqual(s.infer(query((0, 1, 2)))[1], mask((1, 1, 0)))

    def test_interfering_new_keys_do_not_change_confirmed_responses(self):
        s = Grounded()
        older = query((0, 1, 2))
        newer = []
        for role, old in enumerate(older):
            x = old.vector.copy()
            x[3 + role] = 0.0001
            newer.append(Cue(x / np.linalg.norm(x), old.options.copy()))
        s.begin(older)
        s.mask, s.n = mask((1, 0, 2)), 1
        s.finish()
        old_values = [m.scores(c.vector[None]) for m, c in zip(s.mem, older)]
        # Similarity alone must never force the protected answer onto a new key.
        self.assertEqual(s.infer(tuple(newer))[1], ALL)
        s.begin(tuple(newer))
        s.mask, s.n = mask((4, 1, 3)), 1
        s.finish()
        for m, c, v in zip(s.mem, older, old_values):
            np.testing.assert_allclose(m.scores(c.vector[None]), v, rtol=0, atol=1.0e-12)
        self.assertEqual(s.infer(older)[1], mask((1, 0, 2)))
        self.assertEqual(s.infer(tuple(newer))[1], mask((4, 1, 3)))

    def test_read_only_inference_and_no_write_on_unconfirmed_cue(self):
        s = Grounded()
        s.begin(query((0, 1, 2)))
        s.mask, s.n = mask((3, 1, 1)), 1
        s.finish()
        prior = protected(s)
        self.assertEqual(s.infer(query((0, 1, 2), (0, 0, 2)))[1], mask((3, 1, 1)))
        self.assertEqual(s.infer(query((0, 7, 8), (0, 1, 3)))[1], MATCH[0][3])
        self.assertEqual(s.infer(query((4, 7, 8), (5, 0, 0))), (PROGRAMS.index((5, 0, 0)), ALL))
        self.assertEqual(protected(s), prior)
        s.begin(query((0, 1, 2)))
        s.finish()
        self.assertEqual(protected(s), prior)


class OfflineSource:
    """Only deterministic legal white moves and uniform encoded, unlabelled words."""

    def __init__(self):
        self.words = {}
        self.replies = []

    def encode(self, role: int, word: str) -> list:
        i = self.words.setdefault((role, word), len(self.words))
        c = cue(role, i)
        return [c.vector.tolist(), c.options.tolist()]

    def reply(self, board) -> int:
        if board.to_play != -1:
            raise AssertionError('Expected the actual committed black action before a reply')
        self.replies.append(board.move_history[-1])
        return board.legal_moves(include_pass=False)[0]


class JournalTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'student.dat'
        # Avoid all cached embeddings, checkpoints, GTP binaries and network access.
        self.source = OfflineSource()
        rotated = patch.object(live, 'rotated', return_value={})
        rotated.start()
        self.addCleanup(rotated.stop)
        self.archive = live.Archive(self.path, 318, self.source)
        self.words = [f[0][0] for f in live.FIELDS]

    def act(self, op: str, **extra) -> dict:
        return self.archive.handle(dict(op=op, version=self.archive.version, **extra))

    def restart(self):
        before = self.archive.view()
        signature = protected(self.archive.tutor.school)
        calls = len(self.source.replies)
        with patch.object(
            self.source, 'encode', side_effect=AssertionError('Encoder invoked on restart')
        ), patch.object(
            self.source, 'reply', side_effect=AssertionError('Engine invoked on restart')
        ):
            self.archive = live.Archive(self.path, 999, self.source)
        self.assertEqual(self.archive.seed, 318)
        self.assertEqual(self.archive.view(), before)
        self.assertEqual(protected(self.archive.tutor.school), signature)
        self.assertEqual(len(self.source.replies), calls)

    def complete(self):
        while not self.archive.view()['held']:
            t = self.archive.tutor
            if t.state()['pending']:
                self.act('skip')
            elif t.turn == 16:
                self.act('next')
            else:
                self.act('play')
        self.assertEqual(self.archive.tutor.board.move_history[-2:], [100, 100])
        self.assertEqual(len(self.archive.tutor.board.move_history), 66)

    def test_auto_admission_blind_rephrasing_and_recovery(self):
        clean = protected(self.archive.tutor.school)
        graded = []

        def after_both_moves(board, pair, code):
            self.assertEqual(
                len(self.source.replies),
                len(self.archive.records) + 1 - sum(e['op'] == 'next' for e in self.archive.records),
            )
            self.assertIn(self.source.replies[-1], pair)
            graded.append(code)
            return study.verdict(board, pair, code)

        with patch.object(live, 'verdict', side_effect=after_both_moves):
            self.act('play', signal='auto', text=self.words)
            self.complete()
        self.assertEqual(len(graded), self.archive.tutor.paid)
        self.assertEqual(protected(self.archive.tutor.school), clean)
        self.assertEqual(
            [e['action'] for e in self.archive.records if e['op'] == 'play'], self.source.replies
        )
        marked = [e for e in self.archive.records if 'verdict' in e]
        self.assertGreater(len(marked), 0)
        self.assertTrue(
            all(e['ask'] == ('verdict' in e) for e in self.archive.records if e['op'] == 'play')
        )
        accepted = self.act('accept')
        self.assertEqual((accepted['saved'], accepted['paid']), (3, len(marked)))
        self.assertTrue(accepted['history'][-1]['saved'])
        self.restart()
        s = self.archive.tutor.school
        self.assertEqual(s.infer(tuple(s.cues))[1], mask((0, 0, 0)))
        saved = protected(s)
        rewriting = [f[0][-1] for f in live.FIELDS]
        with patch.object(live, 'verdict', side_effect=AssertionError('Blind teacher queried')):
            self.act('play', signal='test', text=rewriting)
            self.complete()
            state = self.act('accept')
        self.assertEqual(state['paid'], len(marked))
        self.assertEqual(state['total'], 48)
        self.assertFalse(state['history'][-1]['saved'])
        self.assertEqual(state['history'][-1]['fee'], 0)
        self.assertEqual(protected(self.archive.tutor.school), saved)
        self.restart()

    def test_manual_correction_pending_restart_and_discard(self):
        baseline = protected(self.archive.tutor.school)
        custom = ['试一试新的量', '偏爱较小的结果', '相等时想想最后一手']
        with self.assertRaises(ValueError):
            self.act('play', signal='auto', text=custom)
        old = self.archive.version
        view = self.act('play', signal='teach', text=custom)
        self.assertTrue(view['pending'])
        self.restart()
        snapshot = self.path.read_bytes()
        with self.assertRaises(ValueError):
            self.archive.handle(dict(op='skip', version=old))
        for op, kwargs in (('mark', dict(correct=1)), ('next', {}), ('play', {}), ('accept', {})):
            with self.assertRaises(ValueError):
                self.act(op, **kwargs)
            self.assertEqual(self.path.read_bytes(), snapshot)
        self.act('mark', correct=False)
        negative = self.archive.tutor.trial.mask
        self.restart()
        corrected = self.act('correct')
        self.assertEqual(corrected['paid'], 1)
        self.assertTrue(corrected['last']['mark'])
        self.assertFalse(corrected['correctable'])
        self.assertEqual(negative ^ self.archive.tutor.trial.mask, ALL)
        self.assertEqual(self.archive.records[-2], dict(op='mark', correct=False))
        with self.assertRaises(ValueError):
            self.act('correct')
        self.restart()
        self.complete()
        self.assertTrue(any(e['op'] == 'skip' for e in self.archive.records))
        state = self.act('discard')
        self.assertEqual(state['paid'], 1)
        self.assertEqual(state['history'][-1]['fee'], 1)
        self.assertFalse(state['history'][-1]['saved'])
        self.assertEqual(protected(self.archive.tutor.school), baseline)
        self.restart()

    def test_atomic_failure_and_replay_validation(self):
        self.act('play', signal='auto', text=self.words)
        old = self.path.read_bytes()
        view = self.archive.view()
        with patch('experiments.keel_live.os.replace', side_effect=OSError('write failure')):
            with self.assertRaises(OSError):
                self.act('play')
        self.assertEqual(self.archive.view(), view)
        self.assertEqual(self.path.read_bytes(), old)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        for k in ('verdict', 'action'):
            records = deepcopy(self.archive.records)
            records[0][k] = (not records[0][k]) if k == 'verdict' else (records[0][k] + 1) % 100
            with self.assertRaises(ValueError):
                self.archive.replay(records)
        self.path.write_bytes(old[:-1])
        with self.assertRaises(ValueError):
            live.Archive(self.path, 318, self.source)
        with self.assertRaises(ValueError):
            self.act('play')


if __name__ == '__main__':
    unittest.main()
