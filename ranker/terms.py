"""Сглаженные остатки кликабельности слов с исключением целого дня показа."""

import ctypes as C
from pathlib import Path
import tempfile

import numpy as np
import pyarrow.parquet as pq

from .native import load

from .metric import groups
from .text import FILES, _batches, _ptr

NAMES = ("mean", "worst", "best", "query", "category", "bigram")

def build(train_idx, pred_idx, sid, y, day):
    """Пишет terms.npz для одного разбиения. Индексы задают полные выдачи."""
    n = len(sid)
    with tempfile.TemporaryDirectory(dir=".") as scratch:
        tmp = Path(scratch).resolve()
        fn = load(__file__, tmp, "terms")
        ptr, integer = C.c_void_p, C.c_int
        fn.argtypes = [integer] + [ptr]*5 + [integer, ptr, integer] + [ptr]*4 + [integer, ptr]
        fn.restype = None
        days, codes = np.unique(day[train_idx], return_inverse=True)
        nf = len(days)
        fold = np.full(n, -1, dtype="i")
        fold[train_idx] = codes
        if (fold[pred_idx] >= 0).any():
            raise ValueError("Разбиения пересекаются")
        fold[pred_idx] = nf
        data = pq.read_table("data.parquet", columns=["pctr", "category"])
        cat = np.ascontiguousarray(data["category"].to_numpy(), dtype="i")
        if len(cat) != n:
            raise ValueError("Длина данных не соответствует разбиению")
        target = y[train_idx]
        sizes, ideal = groups(sid[train_idx], target)
        starts = np.r_[0, np.cumsum(sizes[:-1])]
        gain = target / np.repeat(np.maximum(ideal, 1), sizes)
        p = data["pctr"].to_numpy()[train_idx].astype(float)
        p = (np.maximum(np.nan_to_num(p), 0) + 1e-4)**1.5
        factor = np.add.reduceat(gain, starts) / np.add.reduceat(p, starts)
        baseline = p * np.repeat(factor, sizes)
        residual = np.zeros(n, dtype="f")
        expected = np.zeros(n, dtype="f")
        residual[train_idx] = gain - baseline
        expected[train_idx] = baseline

        # Сокращаем таблицу на небольших выборках и при большом числе дней.
        bits = min(22, max(10, (len(train_idx)*4).bit_length()),
                   max(1, (24_000_000//nf).bit_length()-1))
        table = np.zeros((4, 1 << bits, nf, 2), dtype="f")
        out = np.zeros((n, len(NAMES)), dtype="f")
        for scoring in (False, True):
            pos = 0
            for path in FILES:
                if not scoring and path == "test.parquet":
                    continue
                for query, title, limits in _batches(path):
                    end = pos+len(title)
                    if end > n:
                        raise ValueError("Лишние заголовки при расчёте terms")
                    fn(len(title), *_ptr(query), *_ptr(title), limits.ctypes.data,
                       len(limits)-1, fold[pos:].ctypes.data, nf, cat[pos:].ctypes.data,
                       residual[pos:].ctypes.data, expected[pos:].ctypes.data,
                       table.ctypes.data, bits, out[pos:].ctypes.data if scoring else None)
                    pos = end
            if scoring and pos != n:
                raise ValueError("Не хватает заголовков при расчёте terms")
        path = tmp / "terms.npz"
        np.savez(path, **{"term_"+name: out[:, i] for i, name in enumerate(NAMES)})
        path.replace("terms.npz")
        return True