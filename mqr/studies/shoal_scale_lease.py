"""Compare temporary live predictions and certified, reusable depth."""
from mqr.studies.shoal_scale import Selector


class Lease(Selector):
    """Always permit active full-width trials; release all unneeded banks immediately."""
    def __init__(self):
        super().__init__("live")
        self.fixed = False
        self.owned = 8
        self.state.resize(8)
        self.arm = "live"

