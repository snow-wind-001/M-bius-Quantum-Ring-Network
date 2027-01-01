"""E24. Lossless 80-bit storage for five rotating pairs in Hadamard lattice coordinates."""
from __future__ import annotations

from mqr.studies.lagoon_scale import Bank, Student


def negative(symbol: int) -> int:
    """Symbol zero means missing. Symbols 1..100 correspond to odd coordinates -99..99."""
    return 101-symbol if symbol else 0


def spin(left: int, right: int, phase: int) -> tuple[int, int]:
    """Conjugate a quarter turn by a two-coordinate orthogonal reflection."""
    t = phase & 3
    if t == 0:
        return left, right
    if t == 1:
        return right, negative(left)
    if t == 2:
        return negative(left), negative(right)
    return negative(right), left


class PhaseBank(Bank):
    """Mask 8 bits, phase 2 bits, two 7-bit symbols per active channel."""
    __slots__ = ()

    def __init__(self) -> None:
        self.kind = 'phase'
        self.capacity = 5
        self.begin(0)

    def begin(self, mask: int) -> None:
        if not 0 <= mask <= 255 or mask.bit_count() > self.capacity:
            raise ValueError('Quota exceeded')
        self.data = bytearray((10+14*mask.bit_count()+7)//8)
        self.data[0] = mask

    def push(self, point: int, tag: int) -> None:
        if not 0 <= point < 100 or not 0 <= tag <= 8:
            raise ValueError('Invalid event')
        buf = self.data
        active = buf[0]
        old = int.from_bytes(buf, 'little')
        phase = (old >> 8) & 3
        delta = 1 if point % 2 == 0 else -1
        new = active | (((phase+delta) & 3) << 8)
        slot = (active & ((1 << tag)-1)).bit_count() if active & (1 << tag) else -1
        for j in range(active.bit_count()):
            i = 10+14*j
            x, y = (old >> i) & 127, (old >> (i+7)) & 127
            if j == slot:
                x, y = spin(x, y, -phase)
                if not x:
                    x = point+1
                else:
                    y = point+1
                x, y = spin(x, y, phase)
            x, y = spin(x, y, delta)
            new |= (x | (y << 7)) << i
        buf[:] = new.to_bytes(len(buf), 'little')

    def read(self) -> dict[int, tuple[int, int]]:
        word = int.from_bytes(self.data, 'little')
        phase = (word >> 8) & 3
        values = {}
        i = 10
        for tag in range(8):
            if word & (1 << tag):
                x, y = spin((word >> i) & 127, (word >> (i+7)) & 127, -phase)
                values[tag] = x-1, y-1
                i += 14
        return values


class PackedStudent(Student):
    def __init__(self, mode: str):
        if mode != 'phase5':
            raise ValueError('Expected packed phase arm')
        super().__init__('packed5')
        self.mode = mode
        self.bank = PhaseBank()


def packed_bank(mode: str) -> PhaseBank:
    if mode != 'phase5':
        raise ValueError('Expected packed phase arm')
    return PhaseBank()

