"""Признаки сходства запроса с заголовком и другими объявлениями выдачи."""

import ctypes as C
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .native import load

NAMES = """
q_chars q_words q_nums n_chars n_words n_nums n_caps n_latin special
infix starts exact_recall exact_precision first last position
stem_recall stem_precision fuzzy_recall fuzzy_worst
num_recall num_extra gram_recall gram_precision gram_f1
rel_recall rel_specificity shared shared_rare copies
rel_gram rel_fuzzy rel_stem stem_rank
""".split()
FILES = ("train.parquet", "test.parquet")


def _read(path, columns):
    file = pq.ParquetFile(path)
    for batch in file.iter_batches(batch_size=65536, columns=columns):
        yield [pc.fill_null(batch.column(k).cast(pa.string()), "") for k in columns]


def _batches(path):
    """Переносим последнюю выдачу в начало следующего блока целиком."""
    carry = None
    for block in _read(path, ["search_id", "query", "title"]):
        if carry is not None:
            block = [pa.concat_arrays([x, y]) for x, y in zip(carry, block)]
        ids, query, title = block
        changes = pc.indices_nonzero(pc.not_equal(ids[1:], ids[:-1])).to_numpy()
        if len(changes):
            limits = np.r_[0, changes + 1].astype(np.int32)
            end = int(limits[-1])
            yield query[:end], title[:end], limits
            carry = [a[end:] for a in block]
        else:
            carry = block
    if carry is not None:
        yield carry[1], carry[2], np.array([0, len(carry[0])], dtype=np.int32)


def _ptr(arr):
    # Arrow string хранит смещения в int32, символы — в буфере UTF-8.
    _, offsets, data = arr.buffers()
    return offsets.address + arr.offset * 4, data.address or offsets.address


def build():
    """Записать столбцы txt_* в text.npz в порядке train, затем test."""
    with tempfile.TemporaryDirectory(dir=".") as scratch:
        tmp = Path(scratch)
        run = load(__file__, tmp, "run")
        run.argtypes = [C.c_int] + [C.c_void_p] * 5 + [C.c_int, C.c_void_p, C.c_int]
        run.restype = C.c_int
        for (titles,) in _read(FILES[0], ["title"]):
            if run(len(titles), None, None, *_ptr(titles), None, 0, None, 0):
                raise ValueError("Ошибка подсчёта частот слов в train")

        rows = sum(pq.ParquetFile(path).metadata.num_rows for path in FILES)
        matrix = np.memmap(tmp / "matrix", mode="w+", dtype="f", shape=(rows, len(NAMES)))
        try:
            offset = 0
            for path in FILES:
                for query, title, limits in _batches(path):
                    n = len(title)
                    out = matrix[offset:offset+n]
                    if run(n, *_ptr(query), *_ptr(title), limits.ctypes.data, len(limits) - 1,
                           out.ctypes.data, len(NAMES)):
                        raise ValueError("Ошибка вычисления текстовых признаков")
                    if not np.isfinite(out).all():
                        raise ValueError("Некорректное значение в текстовых признаках")
                    offset += n
                    del out
            if offset != rows:
                raise ValueError("Нарушена длина матрицы текстовых признаков")
            np.savez("text.npz", **{"txt_" + k: matrix[:, j] for j, k in enumerate(NAMES)})
        finally:
            del matrix