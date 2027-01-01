"""E19. Causal delayed-action memory with paid, forward-only state expansion."""

from __future__ import annotations

from array import array
from collections import Counter, deque
from dataclasses import dataclass


WIDTHS = (8, 16, 32)
MODES = ("small", "medium", "large", "queue", "grow", "grow_queue", "keep")
DIST = tuple(tuple((i // 10 - j // 10)**2 + (i % 10 - j % 10)**2 for j in range(100))
             for i in range(100))


def tier(code: int) -> int:
    """Smallest physical width containing the signed address code."""
    return next(w for w in WIDTHS if code < 2*w)


def mask(width: int) -> int:
    return (1 << (2 * width)) - 1


class State:
    """Signed ring cascade. Only allocated tiers receive observations."""

    def __init__(self, width: int, queue: bool = False):
        self.queue = queue
        self.banks = []
        self.resize(width)

    def resize(self, width: int) -> None:
        """Allocate fresh storage at an episode boundary; no retrospective replay."""
        if width not in WIDTHS:
            raise ValueError("bad capacity")
        sizes = [width] if self.queue else [8, 8, 16][:WIDTHS.index(width) + 1]
        self.banks = [array("b", [0]) * size for size in sizes]
        self.width = width
        self.filled = 0

    def start(self) -> None:
        # No read is allowed until a full new prefix has overwritten all slots.
        self.filled = 0

    def observe(self, point: int) -> None:
        if type(point) is not int or not 0 <= point < 100 or self.filled >= 32:
            raise ValueError("need non-pass observations in a 32-move episode")
        carry = point + 1
        for bank in self.banks:
            if self.queue:
                bank[1:] = bank[:-1]
                bank[0] = carry
            else:
                # Signed cyclic permutation, followed by overwrite and inter-ring transfer.
                tail = bank[-1]
                bank[1:] = bank[:-1]
                bank[0] = -tail
                carry, bank[0] = -bank[0], carry
        self.filled += 1

    def votes(self, pair: tuple[int, int]) -> int:
        """One bit per lag/direction, using only state and the currently offered pair."""
        a, b = pair
        if self.filled != 32 or not 0 <= a < 100 or not 0 <= b < 100 or a == b:
            raise ValueError("invalid menu or incomplete episode")
        value, bit = 0, 0
        for bank in self.banks:
            for token in bank:
                da, db = DIST[token - 1][a], DIST[token - 1][b]
                value |= (1 if db < da or (db == da and b < a) else 2) << bit
                bit += 2
        return value


@dataclass
class Evidence:
    width: int = 0
    viable: int = 0
    paid: int = 0
    checked: int = 0
    gains: int = 0
    saved: int | None = None
    rejected: bool = False

    def include(self, width: int) -> None:
        """New hypotheses start with no verdicts. Discard uncommitted off-line bands."""
        if self.saved is None and not self.rejected and width != self.width:
            if width > self.width:
                self.viable |= mask(width) ^ mask(self.width)
            else:
                self.viable &= mask(width)
            self.width = width
            self.checked = self.gains = 0


@dataclass(frozen=True)
class Offer:
    choice: int
    buy: bool
    cold: bool


def decide(evidence: Evidence, votes: int, width: int) -> int:
    """Silent fallback is the first menu point. Shadow bits never cast a vote."""
    if evidence.saved is not None:
        return int(evidence.saved < 2 * width and (votes >> evidence.saved) & 1)
    candidates = evidence.viable & mask(width)
    return int(2 * (votes & candidates).bit_count() > candidates.bit_count())


class Expanding:
    """The student has no board reference, stage identifier, hidden lag, or teacher."""

    def __init__(self, mode: str, *, verification: int = 6):
        if mode not in MODES or verification < 1:
            raise ValueError("unknown policy")
        self.mode = mode
        self.verification = verification
        self.dynamic = mode in ("grow", "grow_queue", "keep")
        self.deployed = self.owned = {"small": 8, "medium": 16, "large": 32, "queue": 32}.get(mode, 8)
        self.state = State(self.deployed, mode in ("queue", "grow_queue"))
        self.ledger = {}
        self.recent = deque(maxlen=16)
        self.pending = None
        self.started = False
        self.paid = self.games = 0
        self.cost = Counter()
        self.events = []

    def start(self) -> None:
        if self.started or self.pending is not None:
            raise ValueError("unfinished episode")
        self.state.start()
        self.started = True

    def observe(self, point: int) -> None:
        if not self.started or self.pending is not None:
            raise ValueError("observation outside prefix")
        self.state.observe(point)

    def offer(self, key: str, pair: tuple[int, int]) -> Offer:
        if not self.started or self.pending is not None:
            raise ValueError("no episode or duplicate commitment")
        votes = self.state.votes(pair)
        item = self.ledger.setdefault(key, Evidence())
        item.include(self.state.width)
        cold = item.saved is not None and tier(item.saved) > self.deployed
        offer = Offer(decide(item, votes, self.deployed), item.saved is None and not item.rejected, cold)
        self.pending = key, offer, votes
        self.cost["resident_slots"] += self.state.width
        self.cost["peak_slots"] = max(self.cost["peak_slots"], self.state.width)
        self.cost["active_slots"] += self.deployed
        self.cost["shadow_slots"] += self.state.width - self.deployed
        self.cost["shadow_games"] += self.state.width > self.deployed
        self.cost["cold"] += cold
        return offer

    def _change(self, kind: str, width: int, key: str, item: Evidence) -> None:
        """Only called after settlement, and therefore visible only on a future prefix."""
        before = self.deployed, self.state.width
        if kind == "probe":
            self.state.resize(width)
        elif kind == "promote":
            self.owned = max(self.owned, width)
            self.deployed = width
        elif kind in ("wake", "sleep", "discard"):
            self.deployed = width
            self.state.resize(width)
        else:
            raise ValueError(kind)
        self.events.append([self.games, self.paid, kind, key, *before, self.deployed, self.state.width,
                            item.paid, item.checked, item.gains])
        self.recent.clear()

    def settle(self, correct: bool | None) -> None:
        """A purchased verdict resolves two alternatives after the game has ended."""
        if self.pending is None:
            raise ValueError("no commitment")
        key, offer, votes = self.pending
        if (offer.buy and type(correct) is not bool) or (not offer.buy and correct is not None):
            raise ValueError("expected exactly one bit iff purchased")
        self.pending = None
        self.started = False
        self.games += 1
        item = self.ledger[key]
        if not offer.buy:
            if offer.cold:
                self._change("wake", tier(item.saved), key, item)
            elif item.saved is not None and self.dynamic and self.mode != "keep":
                self.recent.append(tier(item.saved))
                if (len(self.recent) == self.recent.maxlen and max(self.recent) < self.deployed
                        and self.deployed == self.state.width):
                    self._change("sleep", max(self.recent), key, item)
            else:
                self.recent.clear()
            return

        self.recent.clear()
        self.paid += 1
        item.paid += 1
        actual = offer.choice ^ int(not correct)
        prior = item.viable
        compatible = votes if actual else mask(self.state.width) ^ votes
        item.viable &= compatible
        if not item.viable:
            if self.dynamic and self.state.width < 32:
                width = 2 * self.state.width
                self._change("wake" if width <= self.owned else "probe", width, key, item)
            else:
                item.rejected = True
                self.cost["rejected"] += 1
                if self.state.width > self.deployed:
                    self._change("discard", self.deployed, key, item)
            return
        if prior.bit_count() == 1:
            # The validated prediction has to be unique BEFORE this receipt.
            item.checked += 1
            item.gains += int(not correct)
        if item.viable.bit_count() != 1 or item.checked < self.verification:
            return
        code = item.viable.bit_length() - 1
        needed = tier(code)
        if needed > self.deployed:
            if item.gains < 2:
                return
            self._change("promote", needed, key, item)
        item.saved = code
        self.cost["seals"] += 1

    def diagnostic(self, key: str, votes: int, *, recall: bool = False) -> int:
        """Pure panel scoring. Optional recall uses only an already saved route."""
        item = self.ledger.get(key, Evidence())
        width = self.deployed
        if recall and item.saved is not None:
            width = max(width, tier(item.saved))
        return decide(item, votes, width)

