"""Charge an earlier challenge when an old route dominates the prediction."""
from mqr.studies.dune_consensus import Consensus


class Early(Consensus):
    def __init__(self, name: str='early'):
        if name not in ('early','early_queue','early_table','half'):
            raise ValueError(name)
        self.half = name=='half'
        super().__init__('vote' if self.half else name.replace('early','vote'))

    def offer(self, pair: tuple) -> tuple[int,bool]:
        a, pay = super().offer(pair)
        votes = self.pending[0]
        if (not pay and self.paid==0 and len(self.path)>1 and self.fixed is None
                and self.prior.reshape(4,8).sum(0).max()>.5 and 0<votes<self.mask):
            dropped = (self.mask ^ votes if a else votes).bit_count()
            if not self.half or 2*dropped>=self.mask.bit_count():
                pay = True
                self.pending = (votes,a,pay)
                self.count['sooner'] += 1
        return a,pay

