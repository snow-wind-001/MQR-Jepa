"""Keep inference routing distinct from permission to update stored parameters."""
from __future__ import annotations

import numpy as np

from .visual_routing import ScaledBank
from .visual_slots import WindowFeatures


class ReuseBank(ScaledBank):
    """Fall back to the nearest readout, while preserving admission evidence."""

    def __init__(self, dim: int, score: str = "max", *, hysteresis: float = 2.,
                 limit: int = 4, reserve: bool = False):
        if not np.isfinite(hysteresis) or hysteresis < 1:
            raise ValueError("Hysteresis must be at least one")
        self.hysteresis = hysteresis
        super().__init__(dim,score,limit=limit,reserve=reserve)

    def submit(self, obs: WindowFeatures) -> tuple[dict,dict]:
        result, tag = super().submit(obs)
        tag["rule"] = "ordinary"
        if len(self.slots) == 1:
            return result,tag
        values = np.array([d if d is not None else np.inf for d,_ in tag["distances"]])
        valid = np.array([d is not None and d<=r for d,r in tag["distances"]])
        idx = tag["index"]
        if tag["novel"]:
            idx = int(np.argmin(values))
            tag["rule"] = "uncovered_nearest"
        elif valid.sum()>1 and valid[self.active] and values[self.active] <= self.hysteresis*values[idx]:
            idx = self.active
            tag["rule"] = "overlap_incumbent"
        if idx != tag["index"]:
            key,source,_,_,shadow = self._pending
            slot = self.slots[idx]
            revised = slot.predict(source)
            revised["carry"], revised["clear"] = result["carry"],result["clear"]
            self._pending = (key,source,idx,revised,shadow)
            tag.update(index=idx,old_count=slot.count,before=slot.fingerprint(),history_enabled=slot.enabled)
            result = {k:v.copy() for k,v in revised.items()}
        return result,tag
