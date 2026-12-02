"""A point-in-time series: values indexed by when they became *known*."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd


class PointInTime:
    """Values keyed by ``available_at`` (UTC). ``asof(t)`` returns the latest
    value that was public at ``t``, or ``None`` before the first one.

    Build it with the *publication* time, not the observation date. For
    example the Fed funds rate for Monday is published on Tuesday morning, so
    its ``available_at`` is Tuesday, and a Monday-afternoon trade can't see it.
    """

    def __init__(self, values: pd.Series):
        s = values.dropna()
        idx = pd.DatetimeIndex(s.index)
        if idx.tz is None:
            raise ValueError("PointInTime needs a timezone-aware index (available_at, UTC)")
        s = pd.Series(s.to_numpy(dtype=float), index=idx.tz_convert("UTC").as_unit("ns")).sort_index()
        s = s[~s.index.duplicated(keep="last")]
        self.series = s
        self._t = s.index.asi8
        self._v = s.to_numpy()

    def __len__(self) -> int:
        return len(self._v)

    def asof(self, ts: datetime) -> Optional[float]:
        i = int(np.searchsorted(self._t, pd.Timestamp(ts).value, side="right")) - 1
        return None if i < 0 else float(self._v[i])

    def asof_index(self, index: pd.DatetimeIndex) -> pd.Series:
        """Vectorised ``asof`` for many timestamps (NaN before the first value)."""
        if not len(self._v):
            return pd.Series(np.nan, index=index)
        pos = np.searchsorted(self._t, pd.DatetimeIndex(index).tz_convert("UTC").as_unit("ns").asi8, side="right") - 1
        out = np.where(pos >= 0, self._v[np.clip(pos, 0, None)], np.nan)
        return pd.Series(out, index=index)

    @classmethod
    def from_observations(cls, obs: pd.Series, lag: pd.Timedelta) -> "PointInTime":
        """``obs`` indexed by observation date (naive = UTC midnight). Each value
        becomes known ``lag`` after its observation date."""
        idx = pd.DatetimeIndex(obs.index)
        idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
        return cls(pd.Series(obs.to_numpy(), index=idx + lag))
