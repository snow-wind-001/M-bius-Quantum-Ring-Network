"""Small, feedback-selected finite rotations with the same actual old-margin checks as SGD."""

from __future__ import annotations

import copy
import math
from collections import Counter

import torch
from torch.nn import functional as F

from mqr.studies.go18_growth import FixedFloorsLearner, check_floors


class RotationLearner(FixedFloorsLearner):
    """One prequential 16-label transaction may also change a two-plane read convention."""

    @torch.no_grad()
    def choose_rotation(self, batch, protect: bool, meter: Counter) -> tuple[float, int, tuple | None]:
        model = self.model
        model.meter = meter
        try:
            encoded = model.encode(batch.moves)
            _, cues, routes = encoded
            previous = model.score_encoded(*encoded)
            labels = batch.labels.float()
            group = model.angle_group(cues, routes)
            keys = group * 2 + (cues[:, 1] > 0).long()
            losses = F.binary_cross_entropy_with_logits(previous, labels, reduction="none")
            key = max(keys.unique().tolist(), key=lambda k: float(losses[keys == k].sum()))
            mask = keys == key
            if float(((previous[mask] > 0) == labels[mask].bool()).float().mean()) >= 0.80:
                return 0.0, 0, None
            n = len(self.anchors) if protect else 0
            anchors = self.anchors.data.select(slice(0, n))
            protected = model.encode(anchors.moves) if n else None
            bank = model.angle_table().detach()
            row, col = divmod(key, 2)
            original = float(bank[row, col])
            best, change = float(losses.mean()), 0.0
            base_hits = int(((previous > 0) == labels.bool()).sum())
            for k in (1, -1, 2, -2, 3, -3, 4):
                delta = k * math.pi / 4
                alternative = bank.clone()
                alternative[row, col] = math.remainder(original + delta, 2 * math.pi)
                new = model.score_encoded(*encoded, angles=alternative)
                loss = float(F.binary_cross_entropy_with_logits(new, labels))
                if loss >= best or int(((new > 0) == labels.bool()).sum()) < base_hits:
                    continue
                if n:
                    logits = model.score_encoded(*protected, angles=alternative)
                    margins = (2 * anchors.labels.float() - 1) * logits
                    if bool((margins.double() < self.floors[:n].double() - 1e-5).any()):
                        continue
                best, change = loss, delta
            if not change or float(losses.mean()) - best < 0.01:
                return 0.0, 7, None
            model.set_angle(row, col, math.remainder(original + change, 2 * math.pi))
            return change, 7, (row, col, original)
        finally:
            model.meter = None

    def update(self, batch, committed=None, **kwargs) -> dict:
        result = super().update(batch, committed, **kwargs)
        meter = Counter(result["meter"])
        previous = None
        if not result["accepted"]:
            previous = self.model, self.opt
            self.model, self.opt = copy.deepcopy(previous)
        delta, checks, restore_angle = self.choose_rotation(batch, kwargs.get("protect", True), meter)
        if delta and len(self.anchors) and kwargs.get("protect", True):
            verified = check_floors(self, meter)
            if verified["violations"]:
                self.model.set_angle(*restore_angle)
                delta = 0.0
            else:
                result["min_old_slack"] = verified["min_slack"]
        if delta:
            if not result["accepted"]:
                self.version += 1
            result.update(accepted=True, version=self.version)
        elif previous is not None:
            self.model, self.opt = previous
        result.update(rotation_radians=delta, rotation_checks=checks, meter=dict(meter))
        return result
