"""Comparable-bond baseline: median price of same (rating, maturity-bucket)."""
from __future__ import annotations

import numpy as np
import pandas as pd

_BINS = [0, 1, 3, 5, 7, 10, 15, 20, 50]


def _key(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "r": df["rating"].round().astype(int),
        "b": pd.cut(df["maturity"], _BINS, labels=False, include_lowest=True),
    }, index=df.index)


class ComparableBaseline:
    def fit(self, df: pd.DataFrame) -> "ComparableBaseline":
        t = pd.concat([_key(df), df["price"]], axis=1)
        self.full_ = t.groupby(["r", "b"])["price"].median()
        self.by_rating_ = t.groupby("r")["price"].median()
        self.global_ = float(df["price"].median())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        k = _key(df)
        out = []
        for r, b in zip(k["r"], k["b"]):
            if (r, b) in self.full_.index:
                out.append(self.full_[(r, b)])
            elif r in self.by_rating_.index:
                out.append(self.by_rating_[r])
            else:
                out.append(self.global_)
        return np.asarray(out, dtype=float)
