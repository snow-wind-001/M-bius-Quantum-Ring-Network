"""Fixed one- and two-message retrieval against support-only character TF-IDF."""

from __future__ import annotations

from hashlib import sha256
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from mqr.studies.lagoon_loop import TABLE, TEXTS, load

OUT = TABLE.with_name('lagoon_loop_keys.json')


def score(matrix: np.ndarray, anchors: tuple, test: tuple) -> dict:
    x = matrix.reshape(8, 10, -1)
    prototype = x[:, anchors].mean(1)
    p = prototype / np.maximum(np.linalg.norm(prototype, axis=1, keepdims=True), 1.0e-12)
    similarities = x[:, test] @ p.T
    top = np.isclose(similarities, similarities.max(-1, keepdims=True), rtol=0.0, atol=1.0e-12)
    credit = top[np.arange(8), :, np.arange(8)] / top.sum(-1)
    return dict(
        mean=float(credit.mean()),
        count=float(credit.sum()),
        n=int(credit.size),
        ties=int((top.sum(-1) > 1).sum()),
        by_topic=credit.mean(1).tolist(),
        prediction=similarities.argmax(-1).tolist(),
        test=test,
        anchors=anchors,
    )


def main() -> None:
    keys = load()
    texts = [x for group in TEXTS for x in group]
    result = {}
    for anchors in ((0,), (1,), (0, 1)):
        fit = [group[j] for group in TEXTS for j in anchors]
        vector = TfidfVectorizer(analyzer='char', ngram_range=(1, 4), lowercase=True)
        surface = vector.fit(fit).transform(texts).toarray()
        for name, cols in [('en', (2, 4, 6, 8)), ('zh', (3, 5, 7, 9)), ('all', tuple(range(2, 10)))]:
            row = result[''.join(map(str, anchors)) + '_' + name] = {}
            row['qwen'] = score(np.stack([keys[x] for x in texts]), anchors, cols)
            row['char'] = score(surface, anchors, cols)
            print(anchors, name, *[(v['count'], v['ties']) for v in row.values()])
    OUT.write_text(
        json.dumps(
            dict(source=sha256(TABLE.read_bytes()).hexdigest(), runs=result), allow_nan=False, indent=1
        )
        + '\n'
    )


if __name__ == '__main__':
    main()
