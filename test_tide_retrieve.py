"""Offline tests for fixed support selection and matched exclusion interventions."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import hashlib
import json
import unittest

import numpy as np

from experiments import tide_retrieve as tr


class TideRetrievalTests(unittest.TestCase):
    def test_frequency_mask_depends_on_support_only(self) -> None:
        corpus = ['Any Alpha please', 'Any Beta please', 'Any Theta please',
                  'Consider alpha', 'Consider beta', 'Consider theta']
        terms = tr.selective(corpus)
        self.assertEqual(terms[:3], [('alpha',), ('beta',), ('theta',)])
        self.assertEqual(terms[:3], terms[3:])
        q = ['The example mentions THETA and some unknown words.']
        np.testing.assert_array_equal(tr.lexical(terms, q), [[0,0,1]])
        with self.assertRaises(ValueError):
            tr.selective(['empty', 'empty'])

    def test_maxsim_uses_embeddings_without_identical_word(self) -> None:
        vectors = {'blue': np.array([1.,0.]), 'green':np.array([0.,1.]),
                   'azure':np.array([1.,0.])}
        terms = [('blue',), ('green',)]*2
        query = ['azure']
        np.testing.assert_array_equal(tr.maxsim(terms, query, vectors), [[1.,0.]])
        np.testing.assert_array_equal(tr.lexical(terms, query), [[0,0]])

    def test_counterfactual_groups_equal_bags_and_balanced_alternatives(self) -> None:
        terms = list(combinations(['alpha','beta','charlie','delta','echo'], 3))
        _, texts, keys, rng = tr.panels(terms)
        scores = tr.lexical(terms*2, texts)
        options = tr.candidates(scores, rng)
        self.assertEqual(len(texts), 20)
        for k in range(0, len(texts), 4):
            self.assertEqual(set(keys[k:k+4]), set(options[k]))
            for j in range(k,k+4):
                np.testing.assert_array_equal(options[j], options[k])
                self.assertEqual(Counter(tr.lexemes(texts[k])), Counter(tr.lexemes(texts[j])))
        result = tr.grade(scores, keys, True)
        self.assertEqual((result['hits'], result['strict'], result['tied']), (5, 0, 20))
        self.assertEqual(result['all_four'], 0)

    def test_no_answer_is_a_miss(self) -> None:
        result = tr.metric(np.array([-1,0,1,1]), np.array([2,0,1,3]), True)
        self.assertEqual((result['hits'], result['missing']), (2, 1))
        self.assertEqual(result['distinct_histogram'], [0,0,1,0,0])
        with self.assertRaises(ValueError):
            tr.metric(np.array([1]), np.array([1]), True)

    def test_archived_prompt_order_and_output_accounting(self) -> None:
        if not tr.REPORT.exists():
            self.skipTest('No frozen report')
        data = json.loads(tr.REPORT.read_text())
        protocol = tr.PROTOCOL.read_text().split('\n## 实测')[0].rstrip()
        self.assertEqual(hashlib.sha256(protocol.encode()).hexdigest(), data['plan'])
        self.assertEqual(data['support'], 240)
        self.assertEqual(data['shortlist_hits'], 840)
        long, hard, gold, rng = tr.panels([tuple(row) for row in data['terms']])
        self.assertEqual(data['text'], dict(V=long, X=hard))
        np.testing.assert_array_equal(gold, data['target'])
        r = data['rerank']
        options = np.asarray(r['choices'])
        scores = tr.lexical([tuple(row) for row in data['terms']]*2, hard)
        np.testing.assert_array_equal(options, tr.candidates(scores, rng))
        selected = np.argmax(r['logits'], axis=1)
        pick = options[np.arange(840), selected]
        full = np.where(np.asarray(r['winners']) == np.asarray(r['token_ids'])[selected], pick, -1)
        for key, pred in (('forced', pick), ('full',full)):
            self.assertEqual(tr.metric(pred, gold, True), data['stats']['X']['rerank_'+key])
        np.testing.assert_array_equal((options == gold[:, None]).argmax(1).reshape(-1,4).sum(1), 6)
        for key in ('maxsim','overlap'):
            results = data['stats']['X'][key]
            self.assertEqual((results['hits'], results['tied'], results['strict']), (210, 840, 0))


if __name__ == '__main__':
    unittest.main()
