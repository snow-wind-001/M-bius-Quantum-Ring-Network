"""Offline E28 frame transfer tests with synthetic cue vectors and legal Go histories."""
from collections import Counter
from itertools import combinations, product
import random
import unittest
from unittest.mock import patch

import numpy as np

from experiments import dune_island as island
from experiments import dune_study as study
from mqr.go import GoBoard
from mqr.studies import dune_agent as d
from mqr.studies.buoyant_agent import Cue
from mqr.studies.dune_island import Local
from mqr.studies.shore_go import State


def cue(i: int = 0) -> Cue:
    x = np.zeros(1024)
    x[i] = 1.
    return Cue(x, np.array([.1, .55, .15, .2]))


def dictionary() -> dict:
    """No relation between the synthetic option scores and the hidden lag."""
    return {w: cue(i*6+j) for i, field in enumerate(study.FIELDS[2])
            for j, w in enumerate(field)}


def connect(s: d.Learner, u: str, v: str, k: int) -> None:
    s.maps.setdefault(u, {})[v] = k
    s.maps.setdefault(v, {})[u] = d.INV[k]


def wedge(s: d.Learner, key: str, first: int = 1, second: int = 4) -> tuple:
    source, target = key+"0", key+"1"
    connect(s, source, key, first)
    connect(s, key, target, second)
    return source, target


def load_prefix(s: d.Learner, board: GoBoard) -> None:
    s.open()
    for p in board.move_history:
        s.push(p)


def teach(s: d.Learner, u: str, v: str, x: Cue, code: int, seed: int = 43) -> None:
    """Only the simulator can see the program. Buy all 32 answers for a hard certificate."""
    s.begin(u, v, x, fixed=32)
    rng = random.Random(seed)
    for _ in range(2):
        board = study.prefix(rng)
        load_prefix(s, board)
        for _ in range(16):
            pair = tuple(study.menu(board, rng, 2))
            a, buy = s.offer(pair)
            assert buy
            prefix = board.move_history[:]
            board.play(pair[a])
            s.push(pair[a])
            white = study.menu(board, rng, 1)[0]
            board.play(white)
            s.push(white)
            s.settle(a == study.judge(prefix, pair, code))
            assert s.mask & (1 << code)
        board.play(100)
        board.play(100)
        assert board.game_over
    assert s.mask == 1 << code
    s.finish()


class DihedralTest(unittest.TestCase):
    def test_exact_d4_isometries_and_independent_teacher(self):
        self.assertEqual(len({g.tobytes() for g in d.GROUP}), 8)
        for k, g in enumerate(d.GROUP):
            np.testing.assert_array_equal(g.T @ g, np.eye(2))
            self.assertEqual(round(np.linalg.det(g)), 1 if k < 4 else -1)
            np.testing.assert_array_equal(d.GROUP[d.INV[k]], g.T)
            self.assertEqual(sorted(d.IMAGE[k]), list(range(100)))
            self.assertEqual(list(d.IMAGE[k]), [study.image(p, k) for p in range(100)])
        self.assertNotEqual(d.rotate((1, 4)), d.rotate((4, 1)))
        for a, b in product(range(8), repeat=2):
            k = study.relative(a, b)
            self.assertEqual(d.MUL[b][d.INV[a]], k)
            for p in range(100):
                self.assertEqual(study.image(study.image(p, a), k), study.image(p, b))

    def test_products_follow_action_order_and_table(self):
        for seq in product(range(8), repeat=3):
            for backwards in (True, False):
                k = d.rotate(seq, backwards)
                self.assertEqual(d.rotate(seq, backwards, table=True), k)
                p = 12
                for g in (seq[::-1] if backwards else seq):
                    p = study.image(p, g)
                self.assertEqual(study.image(12, k), p)
            inv = tuple(d.INV[g] for g in seq[::-1])
            self.assertEqual(d.rotate(seq + inv), 0)

    def test_teacher_remains_independent_and_breaks_ties_by_index(self):
        moves = list(range(32))
        with patch.object(d, "IMAGE", None), patch.object(d, "GROUP", None), \
                patch.object(d, "MUL", None):
            self.assertEqual(study.image(12, 1), 28)
            self.assertEqual(study.image(12, 4), 17)
            self.assertEqual(study.judge(moves, (30, 32), 0), 0)
            self.assertEqual(study.judge(moves, (32, 30), 0), 1)
            self.assertEqual(study.judge(moves, (0, 99), 24), 0)

    def test_shortest_path_insertion_order_and_inverse(self):
        s = d.Learner()
        connect(s, "q", "z", 4)
        connect(s, "q", "a", 2)
        connect(s, "a", "t", 3)
        connect(s, "z", "t", 1)
        self.assertEqual(d.path_of(s.maps, "q", "t"), (4, 1))
        self.assertEqual(d.path_of(s.maps, "q", "new"), ())
        connect(s, "q", "t", 3)
        self.assertEqual(d.path_of(s.maps, "q", "t"), (3,))
        self.assertEqual(d.path_of(s.maps, "t", "q"), (1,))


class CausalityTest(unittest.TestCase):
    def test_sliding_window_and_legal_action_oracle(self):
        rng = random.Random(29009)
        board = study.prefix(rng)
        assert len(board.move_history) == 32
        students = []
        for w in (8, 16, 32):
            for queue in (True, False):
                s = d.Learner()
                s.state = State(w, queue)
                s.opened = True
                for p in board.move_history:
                    s.push(p)
                students.append(s)
        for _ in range(32):
            before = board.position_key()
            pair = tuple(study.menu(board, rng, 2))
            self.assertEqual(board.position_key(), before)
            self.assertNotEqual(pair[0], pair[1])
            self.assertTrue(all(board.is_legal(p) and p < 100 for p in pair))
            oracle = sum(study.judge(board.move_history, pair, j) << j for j in range(32))
            for s in students:
                allowed = sum(g for depth, g in zip(d.DEPTHS, d.H) if depth <= s.state.width)
                for m in (allowed, allowed & rng.getrandbits(32)):
                    self.assertEqual(d.candidates(s.state, pair, m), oracle & m)
            board.play(pair[0])
            for s in students:
                s.push(pair[0])
        board.play(100)
        board.play(100)
        self.assertTrue(board.game_over)

    def test_equal_boards_and_menus_can_require_opposite_actions(self):
        # Non-touching stones make the same-colour transposition legal without capture.
        moves = [p for p in range(100) if (p//10+p%10) % 2 == 0][:32]
        for j, lag in enumerate(d.DEPTHS):
            left, right = GoBoard(10), GoBoard(10)
            altered = moves.copy()
            i = 32-lag
            other = i-2 if i >= 2 else i+2
            altered[i], altered[other] = altered[other], altered[i]
            rings = []
            for board, series in ((left, moves), (right, altered)):
                state = State(max(8, lag))
                for p in series:
                    self.assertTrue(board.is_legal(p))
                    board.play(p)
                    state.observe(p)
                rings.append(state)
            self.assertEqual(left.position_key(), right.position_key())
            self.assertEqual(left.legal_moves(), right.legal_moves())
            options = left.legal_moves(include_pass=False)
            for k in range(8):
                code = 8*j+k
                pair = next(q for q in combinations(options, 2)
                            if study.judge(moves, q, code) != study.judge(altered, q, code))
                for series, state in zip((moves, altered), rings):
                    expected = study.judge(series, pair, code)
                    self.assertEqual(d.candidates(state, pair, 1 << code), expected << code)

    def test_partial_evidence_is_local_and_requires_a_real_receipt(self):
        s = Local()
        q = cue()
        board = study.prefix(random.Random(417))
        pair = tuple(study.menu(board, random.Random(51), 2))
        s.begin("a", "b", q, fixed=1)
        load_prefix(s, board)
        a, buy = s.offer(pair)
        self.assertTrue(buy)
        self.assertEqual(s.mask, d.FULL)
        self.assertEqual(s.paid, 0)
        self.assertFalse(s.maps or s.words or s.credits)
        s.settle(None)  # requested but no verdict delivered
        s.finish()
        self.assertFalse(s.partial or s.maps or s.words or s.credits)
        s.begin("a", "b", q, fixed=1)
        load_prefix(s, board)
        a, _ = s.offer(pair)
        s.settle(a == study.judge(board.move_history, pair, 18))
        support = s.mask
        self.assertGreater(support.bit_count(), 1)
        self.assertLess(support.bit_count(), 32)
        s.finish()
        self.assertEqual(s._proposal("a", "b", q)[0], support)
        self.assertEqual(s._proposal("b", "a", q)[0], d.FULL)
        self.assertEqual(s._proposal("a", "b", cue(1))[0], d.FULL)
        self.assertEqual(s._proposal("a", "c", q)[0], d.FULL)
        self.assertEqual(s.count["paid"], 1)
        self.assertFalse(s.maps or s.words or s.credits)

    def test_illegal_input_and_unpurchased_feedback_are_rejected(self):
        s = d.Learner()
        with self.assertRaises(ValueError):
            s.begin("a", "a", cue())
        with self.assertRaises(ValueError):
            s.begin("a", "b", Cue(np.zeros(1024), cue().options))
        with self.assertRaises(ValueError):
            s.begin("a", "b", cue(), fixed=33)
        with self.assertRaises(ValueError):
            s.push(0)
        s.begin("a", "b", cue(), fixed=0)
        s.open()
        with self.assertRaises(ValueError):
            s.offer((1, 2))
        with self.assertRaises(ValueError):
            s.push(100)
        for p in range(32):
            s.push(p)
        for bad in ((4, 4), (-1, 1), (1, 100)):
            with self.assertRaises(ValueError):
                s.offer(bad)
        _, buy = s.offer((37, 51))
        self.assertFalse(buy)
        for invalid in (lambda: s.offer((2, 3)), s.finish, lambda: s.settle(True)):
            with self.assertRaises(ValueError):
                invalid()
        s.settle(None)
        s.finish()
        self.assertFalse(s.maps or s.words or s.partial)
        self.assertEqual(s.count["paid"], 0)

    def test_confirmed_word_inverse_and_protected_readout(self):
        s = d.Learner()
        teach(s, "A", "B", cue(), 1)
        self.assertEqual(s.infer("B", "A", cue()), d.INV[1])
        self.assertEqual(s._proposal("A", "B", cue(2))[0], d.T[1])
        self.assertEqual(s._proposal("M", "N", cue())[0], d.H[0])
        before = s.memory.scores(cue().vector[None])
        teach(s, "C", "D", cue(1), 27, 88)
        np.testing.assert_allclose(s.memory.scores(cue().vector[None]), before, atol=1.e-10)
        q = Cue(cue().vector.copy(), np.array([0., 0., 0., 1.]))
        # A repeated vector is the same key even if its soft options now favour another lag.
        self.assertEqual(s.infer("A", "B", q), 1)
        self.assertEqual(s.count["paid"], 64)
        self.assertEqual(s.count["edge"], 2)
        self.assertEqual(s.count["word"], 2)
        self.assertLess(s.memory.drift, 1.e-10)


class TransferTest(unittest.TestCase):
    def test_connected_evidence_comes_only_from_purchased_certificates(self):
        s = Local()
        x, y = wedge(s, "u")
        r, t = wedge(s, "v")
        before = s.weights.copy()
        s.begin(x, y, cue(), fixed=0)
        s.finish()
        self.assertFalse(s.credits)
        np.testing.assert_array_equal(s.weights, before)
        valid = d.rotate((1, 4))
        teach(s, x, y, cue(), valid)
        self.assertEqual(s.support(x), (1, -3))
        self.assertEqual(s.support(r), (0, 0))
        teach(s, x, y, cue(), valid)
        self.assertEqual(s.support(x), (1, -3))  # a known edge is not a fresh composition
        teach(s, r, t, cue(), valid)
        self.assertEqual(s.support(r), (1, -3))
        w, z = wedge(s, "w")
        connect(s, "u", "w", 2)
        self.assertEqual(s.support(w), (1, -3))
        np.testing.assert_allclose(s._proposal(w, z, cue())[1].reshape(4,8).sum(0), .125)
        connect(s, "v", "w", 1)
        self.assertEqual(s.support(z), (2, -6))
        self.assertEqual(s.infer(w, z, cue()), valid)
        self.assertEqual(s.count["trials"], 2)
        self.assertEqual(s.count["edge"], 2)

    def test_local_admission_and_competing_baselines(self):
        for arm in ("island", "global", "separate", "soft", "reset", "blind", "exact"):
            s = Local(arm)
            x, y = wedge(s, "u")
            connect(s, "p", "q", 0)
            s.credits["p"] = (4, -7)
            s.begin(x, y, cue(), fixed=6)
            self.assertEqual(s.audit[-1][1], arm == "global")
            self.assertEqual(s.fixed, None if arm == "reset" else 6)
            if arm == "blind":
                np.testing.assert_allclose(s.prior.reshape(4,8).sum(1), .25)
            s.finish()
        s = Local()
        x, y = wedge(s, "u")
        for score, expected in (((1, 0), None), ((2, 2), None), ((2, 3), True), ((2, 1), False)):
            s.credits[x] = score
            s.begin(x, y, cue())
            self.assertEqual(s.audit[-1][1], expected is not None)
            if expected is not None:
                self.assertEqual(s.guess.best % 8, d.rotate((1, 4), expected))
            s.finish()
        s.credits[x] = (2,2)
        s.maps["u"][y] = 2
        s.maps[y]["u"] = d.INV[2]
        s.begin(x, y, cue())
        self.assertTrue(s.audit[-1][1])  # tie is safe only when the two matrices agree

    def test_confident_stopping_does_not_certify_an_ambiguous_edge(self):
        decisions = []
        for policy in ("island", "exact"):
            s = Local(policy)
            teach(s, "A", "B", cue(), 1)
            x, y = wedge(s, "w")
            s.credits[x] = (2, -6)
            s.begin(x, y, cue())
            board = study.prefix(random.Random(104))
            load_prefix(s, board)
            best = s.guess.best
            options = board.legal_moves(include_pass=False)
            # Select a diagnostic split with a paid receipt leaving non-singleton support.
            for pair in combinations(options, 2):
                votes = d.candidates(s.state, pair, s.mask)
                keep = votes if votes & (1 << best) else s.mask ^ votes
                if 2 <= keep.bit_count() <= 3:
                    break
            else:
                self.fail("No diagnostic split")
            _, buy = s.offer(pair)
            self.assertTrue(buy)
            s.settle(True)
            self.assertGreaterEqual(s.guess.confidence, .975)
            self.assertEqual(s.mask, keep)
            self.assertIsNone(d.single(s.mask, d.T))
            # The last-window rule would normally buy any unresolved disagreement.
            s.turn = 23
            pair = next(z for z in combinations(options, 2)
                        if d.candidates(s.state, z, keep) not in (0, keep))
            _, buy = s.offer(pair)
            decisions.append(buy)
            s.settle(None)
            s.finish()
            self.assertNotIn(y, s.maps[x])
            self.assertEqual(s.support(x), (2, -6))
            self.assertEqual(s.partial[x, y, cue().vector.tobytes()], keep)
        self.assertEqual(decisions, [False, True])

    def test_paid_counterexample_overrides_prior_without_altering_old_edges(self):
        s = Local()
        x, y = wedge(s, "u")
        s.credits[x] = (2, -6)
        old = {u: links.copy() for u, links in s.maps.items()}
        self.assertEqual(s.infer(x, y, cue()) % 8, d.rotate((1,4)))
        contrary = next(i for i in range(8) if i not in (d.rotate((1,4)), d.rotate((4,1))))
        teach(s, x, y, cue(), contrary)
        self.assertEqual(s.support(x), (-1, -9))
        self.assertEqual(s.infer(x, y, cue()), contrary)
        self.assertEqual(s.infer(y, x, cue()), d.INV[contrary])
        for u, links in old.items():
            for v, k in links.items():
                self.assertEqual(s.maps[u][v], k)
        counts = s.count.copy()
        frozen = s.weights.copy()
        for _ in range(3):
            s.infer(x, "unknown", cue(7))
        self.assertEqual(s.count, counts)
        np.testing.assert_array_equal(s.weights, frozen)
        self.assertNotIn("unknown", s.maps)

    def test_order_frequency_and_uniform_controls(self):
        for arm in ("rigid", "separate", "frequency", "abelian", "transfer", "blind"):
            s = d.Learner(arm)
            x, y = wedge(s, "w", 4, 1)
            s.weights[:] = [1., 0., 0.]
            s.freq[7] = 10
            mask, prior, path, _ = s._proposal(x, y, cue())
            p = prior.reshape(4,8).sum(0)
            self.assertEqual(mask, d.FULL)
            self.assertEqual(path, (4, 1))
            if arm == "frequency":
                np.testing.assert_allclose(p, s.freq/s.freq.sum())
            elif arm == "separate":
                np.testing.assert_allclose(p, .125)
            else:
                order = tuple(sorted(path)) if arm == "abelian" else path
                self.assertEqual(int(p.argmax()), d.rotate(order))
                self.assertGreater(p.max(), .95)

    def test_shuffle_preserves_words_edges_frequencies_and_revisits(self):
        for seed in (28101, 28127, 28201, 28213):
            a, b = study.schedule(seed), study.schedule(seed, True)
            self.assertEqual(len(a), 60)
            self.assertEqual(len({frozenset((r.u, r.v)) for r in a}), 50)
            self.assertEqual(set(r.code//8 for r in a[:4]), set(range(4)))
            self.assertFalse({r.text for r in a} & {r.held for r in a})
            self.assertEqual(Counter(r.code%8 for r in a[:10]), Counter(r.code%8 for r in b[:10]))
            for r, t in zip(a, b, strict=True):
                self.assertEqual((r.u, r.v, r.text, r.held, r.stage, r.repeat, r.code//8),
                                 (t.u, t.v, t.text, t.held, t.stage, t.repeat, t.code//8))
                if r.repeat >= 0:
                    self.assertLess(a[r.repeat].stage, r.stage)
                    self.assertEqual(a[r.repeat].code, r.code)
                    self.assertEqual(b[t.repeat].code, t.code)
                elif r.stage:
                    self.assertEqual(r.code, t.code)

    def test_full_offline_runs_queue_table_and_learner_restoration(self):
        original = study.Learner
        with patch.object(study, "rotated", return_value=dictionary()):
            for runner, policy in ((study, "transfer"), (island, "island")):
                records = [runner.run((28109, m))[2] for m in (policy, "queue", "table")]
                self.assertIs(study.Learner, original)
                self.assertEqual(len({v["digest"] for v in records}), 1)
                self.assertEqual(records[1]["count"]["slots"], 120*32)
                self.assertEqual(records[2]["step"], 0.)
                self.assertGreater(records[0]["step"], 0.)
                for rec in records:
                    self.assertEqual(rec["count"]["boards"], 120)
                    self.assertEqual(rec["count"]["choices"], 1920)
                    self.assertEqual(sum(t["paid"] for t in rec["ledger"]), rec["count"]["paid"])
                    self.assertEqual([t["paid"] for t in rec["ledger"][:10]], [6]*10)
                    self.assertEqual(len(rec["exams"]), 6)
                    for item in rec["ledger"]:
                        self.assertEqual(len(item["trace"]), item["paid"]+1)
                        self.assertEqual(len(item["margin"]), 2)
                        if runner is island:
                            self.assertEqual(item["proposed"], item["trace"][0]%8)
                            self.assertEqual(len(item["credit"]), 2)
                self.assertEqual([t["trace"] for t in records[0]["ledger"]],
                                 [t["trace"] for t in records[2]["ledger"]])
            late = island.run((28109,"late"))[2]
            self.assertEqual(late["count"]["boards"], 100)
            self.assertEqual(late["ledger"][0]["i"], 10)
            with patch.object(study, "run", side_effect=RuntimeError("controlled interruption")):
                with self.assertRaises(RuntimeError):
                    island.run((28109, "island"))
            self.assertIs(study.Learner, original)


if __name__ == "__main__":
    unittest.main()
