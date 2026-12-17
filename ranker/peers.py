"""Сравнения с близкими объявлениями внутри текущей выдачи без истории меток."""

import ctypes as C
from pathlib import Path
import tempfile

import numpy as np
import pyarrow.parquet as pq

from .native import load

from .text import FILES, _batches, _ptr

NAMES = """
similarity closest near_ratio viewed_match viewed_price
price_diff price_deviation price_rank age_diff ctr_diff ctr_rank query_diff
cost_neighbors cost_match cost_age cost_query
age_neighbors age_match age_cost age_ctr
joint_diff joint_rank joint_density
""".split()

# Попарные сравнения заголовков используют тот же разбор токенов, что и text.
def build():
    """Записать peers.npz."""
    with tempfile.TemporaryDirectory(dir=".") as scratch:
        tmp = Path(scratch).resolve()
        fn = load(__file__, tmp, "peers")
        fn.argtypes = [C.c_void_p]*3 + [C.c_int, C.c_void_p, C.c_void_p, C.c_int]
        n = pq.ParquetFile("data.parquet").metadata.num_rows
        with np.load("base.npz") as base, np.load("text.npz") as text:
            x = np.column_stack([
                np.log1p(np.maximum(0, base["price"])),
                np.log1p(np.maximum(0, base["item_age_days"])),
                base["pctr"], base["user_item_views_7d"], text["txt_fuzzy_recall"],
            ]).astype(np.float32, copy=False)
        np.nan_to_num(x, copy=False, posinf=0, neginf=0)
        if len(x) != n:
            raise ValueError("Разная длина таблиц признаков")
        out = np.zeros((n, len(NAMES)), dtype=np.float32)
        offset = 0
        for path in FILES:
            for _, title, limits in _batches(path):
                if offset+len(title) > n:
                    raise ValueError("Лишние заголовки в наборе")
                status = fn(*_ptr(title), limits.ctypes.data, len(limits)-1,
                            x[offset:].ctypes.data, out[offset:].ctypes.data, len(NAMES))
                if status == -2:
                    raise ValueError("В выдаче больше 4096 объявлений.")
                if status:
                    raise RuntimeError("Неверное число признаков peers")
                offset += len(title)
        if offset != n:
            raise ValueError("Не хватает заголовков в наборе")
        archive = tmp / "peers.npz"
        np.savez(archive, **{"peer_"+k: out[:, j] for j, k in enumerate(NAMES)})
        archive.replace("peers.npz")
        return True