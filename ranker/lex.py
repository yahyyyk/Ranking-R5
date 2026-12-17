"""Дополнительные признаки совпадения слов, чисел и последовательностей символов."""

import ctypes as C
from pathlib import Path
import tempfile

import numpy as np
import pyarrow.parquet as pq

from .native import load

from .text import FILES, _read, _batches, _ptr

NAMES = """edit_cover edit_prec edit_worst ordered phrase numeric_gap
span_p span_r subseq_f1 subseq_r
idf4_r idf4_p idf4_f1 typical typical_sqrt novel extra_common extra_pct
rel_edit rel_prec rel_ordered rel_span rel_idfr rel_idff rel_common
gap_edit gap_prec gap_ordered gap_span gap_idfr gap_idff gap_common""".split()


def build():
    """Подсчитать частоты на train и сравнить тексты внутри каждой выдачи."""
    with tempfile.TemporaryDirectory(dir=".") as scratch:
        tmp = Path(scratch)
        run = load(__file__, tmp, "run")
        run.argtypes = [C.c_int] + [C.c_void_p] * 5 + [C.c_int, C.c_void_p, C.c_int]
        run.restype = C.c_int
        for (titles,) in _read(FILES[0], ["title"]):
            status = run(len(titles), None, None, *_ptr(titles), None, 0, None, 0)
            if status == -1:
                raise ValueError("Текст превышает лимит слов или длину заголовка.")
            if status:
                raise ValueError("Ошибка подсчёта частот слов в train")

        rows = sum(pq.ParquetFile(path).metadata.num_rows for path in FILES)
        width = len(NAMES)
        matrix = np.memmap(tmp / "matrix", mode="w+", dtype="f", shape=(rows, width))
        try:
            offset = 0
            for path in FILES:
                for query, title, limits in _batches(path):
                    n = len(title)
                    out = matrix[offset:offset+n]
                    status = run(n, *_ptr(query), *_ptr(title), limits.ctypes.data,
                                 len(limits) - 1, out.ctypes.data, width)
                    if status in (-1, -2):
                        # Сверхдлинный текст превышает рабочие буферы динамического программирования.
                        raise ValueError("Текст превышает лимит слов или длину заголовка.")
                    if status or not np.isfinite(out).all():
                        raise ValueError("Ошибка расчёта дополнительных текстовых признаков")
                    offset += n
                    del out
            if offset != rows:
                raise ValueError("Нарушена длина матрицы дополнительных признаков")
            np.savez(tmp / "lex.npz", **{"lex_" + k: matrix[:, j] for j, k in enumerate(NAMES)})
            (tmp / "lex.npz").replace("lex.npz")
            return True
        finally:
            del matrix