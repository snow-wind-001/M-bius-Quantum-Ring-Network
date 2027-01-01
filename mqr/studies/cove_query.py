"""E36 classroom address correction. Clear instructions and opt-in conventions stay isolated."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import re

import numpy as np

from mqr.studies.loom_words import LAGS


NUMBERS = {
    '一': 1, '两': 2, '二': 2, '四': 4, '八': 8, '十六': 16, '三十二': 32, '卅二': 32,
}
FORMS = re.compile(r'[0-9]+|[零一二两三四五六七八九十廿卅百千]+')
SLOTS = ((0, 1), (2, 5), (3, 4))
BITS = np.array(list(product((0, 1), repeat=4)))
SLOTS_BY_STYLE = np.asarray(SLOTS)[np.arange(3), BITS[:, :3]]
REJECT = re.compile(r'^(?:不要|不用|无需|无须|不看|不算|不数|不管|不考虑|不是|别|略过|忽略|排除)')
CHAIN = r'串|连[通起着上线]|棋块|整块|这块|大龙'
PATTERNS = (
    r'气|自由度|呼吸|相邻空|空位',
    r'(?:' + CHAIN + r').*(?:规模|大小|多大|多少|子数|几颗|长度|几子|数目|总数)|连起来的',
    r'边界|盘边|盘沿|边线|外沿|到边|的边|一边|盘线|几线|离边|到盘边|边缘',
    r'白|对方|敌人|对手',
    r'密|周围|周边|附近|局部|邻近|这片|这一带|周遭',
    r'盘心|天元|中心|中央|正中|中点|中间',
)


def _field(j: int, phrase: str) -> None:
    if type(j) is not int or j not in (0, 1) or not isinstance(phrase, str) or not phrase.strip():
        raise ValueError('Expected a field index and a nonempty phrase')


def _scores(raw: np.ndarray) -> np.ndarray:
    x = np.asarray(raw, dtype=np.float64)
    if x.shape != (6,) or not np.isfinite(x).all():
        raise ValueError('Expected six finite scores')
    return x.copy()


def _clauses(phrase: str) -> str:
    parts = re.split(r'[,，；;。]', phrase.strip())
    return ' '.join(p.strip() for p in parts if not REJECT.search(p.strip()))


def _lag(t: str) -> int | None:
    """Closed grammar for Black to act after uninterrupted alternating stone plays."""
    if not re.search('[\u4e00-\u9fff]', t):
        return None
    black = bool(re.search('黑|我方|自己|我放|我上', t))
    white = bool(re.search('白|对方|对手', t))
    full_round = bool(re.search(r'黑白各走|双方各走', t))
    # The qualifier "each side plays one" describes the unit, not another time.
    refs = FORMS.findall(re.sub(r'(?:黑白|双方)各走一手', '', t))
    if len(refs) > 1:
        return None
    if refs:
        token = refs[0]
        n = int(token) if token.isdigit() and len(token) <= 2 else NUMBERS.get(token)
        if n is None or n not in LAGS:
            return None
        if full_round and '轮' in t:
            n *= 2
        elif black and not white and re.search(r'(?:第|倒数).*黑|黑.*(?:第|倒数)', t):
            n *= 2
        elif white and not black and re.search(r'(?:第|倒数).*白|白.*(?:第|倒数)', t):
            n = 2*n - 1
        elif not re.search('手|步|着|落点|颗|轮|棋', t):
            return None
        return n if n in LAGS else None
    if black and white:
        return None
    if re.search(r'上[回一次着手步]|最近|刚|最后|最新', t):
        return 2 if black else 1
    return None


def lexical(field: int, phrase: str) -> int | None:
    """Answer only within a small deterministic grammar. Indices match E35."""
    _field(field, phrase)
    text = _clauses(phrase)
    if field:
        lag = _lag(text)
        return LAGS.index(lag) if lag is not None else None
    hits = [i for i, pattern in enumerate(PATTERNS) if re.search(pattern, text)]
    if 0 in hits and not set(hits).intersection({2, 5}):
        return 0
    if len(hits) == 1:
        return hits[0]
    return None


def resolve(field: int, phrase: str, raw: np.ndarray) -> np.ndarray:
    """Correct a clear six-way address. Preserve raw values on agreement or abstention."""
    x = _scores(raw)
    idx = lexical(field, phrase)
    if idx is not None and x.argmax() != idx:
        x[idx] = x.max() + 4.
    return x


class ClearAddress:
    """Wrap an existing E35 score source. No archive, no speech labels and no score cache."""

    def __init__(self, source):
        self.source = source

    def encode(self, field: int, phrase: str) -> list[float]:
        return resolve(field, phrase, self.source.encode(field, phrase)).tolist()


def _concept(text: str, raw: np.ndarray | None) -> np.ndarray:
    """Group evidence for a convention request, without access to its examples or labels."""
    if raw is not None:
        x = _scores(raw)
        w = np.exp(x - x.max())
        return w[np.asarray(SLOTS)].sum(axis=1) / w.sum()
    hits = np.array([bool(re.search(p, text)) for p in (
        CHAIN, r'棋盘|全盘|盘上|盘面|几何|距离|位置|方位', r'附近|邻近|周围|子力|这一带|周边|旁边')])
    return hits / hits.sum() if hits.any() else np.full(3, 1/3)


def _hypotheses(field: int, phrase: str, raw: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Return [16 styles, latent concepts] addresses and a within-lesson prior."""
    _field(field, phrase)
    if not field:
        return SLOTS_BY_STYLE, _concept(phrase, raw)
    refs = [m.group() for m in re.finditer(r'(?:' + FORMS.pattern + r')轮', _clauses(phrase))]
    n = _lag(refs[0]) if len(refs) == 1 else None
    if n not in LAGS[:-1]:
        raise ValueError('A convention requires one explicit count of 1 to 16 rounds')
    return LAGS.index(n) + BITS[:, 3:], np.ones(1)


@dataclass(frozen=True)
class Offer:
    """A probe row in a supplied menu and the decision BEFORE obtaining the answer."""
    row: int
    decision: int


class Conventions:
    """Finite teacher profile. Use one instance per teacher, never share blind feedback."""

    def __init__(self):
        self.prob = np.full(16, 1/16)
        self.pending = None
        self.joint = None
        self.axes = None
        self.paid = 0
        self.fees = 0

    def begin(self, field: int, phrase: str, raw: np.ndarray | None) -> None:
        """Opt into a new convention lesson. None for raw selects the lexical-only control."""
        if self.joint is not None:
            raise RuntimeError('Finish current lesson first')
        axes, prior = _hypotheses(field, phrase, raw)
        self.axes = axes
        self.joint = self.prob[:, None] * prior
        self.fees = 0

    @staticmethod
    def _mix(axes: np.ndarray, joint: np.ndarray) -> np.ndarray:
        return np.bincount(axes.ravel(), weights=joint.ravel(), minlength=6)

    def predict(self, field: int, phrase: str, raw: np.ndarray | None) -> np.ndarray:
        """A new lesson's [6] address probabilities from committed knowledge alone."""
        axes, prior = _hypotheses(field, phrase, raw)
        return self._mix(axes, self.prob[:, None] * prior)

    def posterior(self) -> np.ndarray:
        if self.joint is None:
            raise RuntimeError('Missing active lesson')
        return self._mix(self.axes, self.joint)

    def offer(self, decisions: np.ndarray) -> Offer | None:
        """Select among binary [legal comparisons,6 addresses], before any verdict."""
        if self.pending is not None:
            raise RuntimeError('Already requested feedback')
        values = np.asarray(decisions)
        if (values.ndim != 2 or values.shape[1] != 6 or not len(values)
                or not ((values == 0) | (values == 1)).all()):
            raise ValueError('Expected a nonempty binary menu of six columns')
        mass = self.posterior()
        if self.fees >= 3 or mass.max() >= .95:
            return None
        scores = values @ mass
        row = int(np.abs(scores - .5).argmin())
        if min(scores[row], 1-scores[row]) <= 1e-10:
            return None
        self.pending = values[row].copy()
        return Offer(row, int(scores[row] > .5))

    def answer(self, decision: int) -> None:
        """Use one paid answer to update the current joint distribution exactly once."""
        if type(decision) is not int or decision not in (0, 1):
            raise ValueError('Expected a binary choice')
        if self.pending is None:
            raise RuntimeError('No outstanding request')
        likelihood = np.where(self.pending[self.axes] == decision, .98, .02)
        self.joint *= likelihood
        self.joint /= self.joint.sum()
        self.pending = None
        self.paid += 1
        self.fees += 1

    def close(self) -> None:
        """Drop the transient phrase and keep only a 16-entry distribution over conventions."""
        if self.joint is None or self.pending is not None:
            raise RuntimeError('No lesson to close, or verdict pending')
        if self.fees:
            self.prob = self.joint.sum(axis=1)
        self.joint = self.axes = None
