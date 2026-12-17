"""NDCG@10 из задания. Строки внутри каждой выдачи уже отсортированы по item_id."""

import numpy as np

DISCOUNT = 1 / np.log2(2 + np.arange(10))
CUMULATIVE = np.r_[0, np.cumsum(DISCOUNT)]


def groups(sid, y):
    """Длины групп и идеальный DCG с линейной шкалой 0, 1, 3."""
    starts = np.r_[0, np.flatnonzero(np.diff(sid)) + 1]
    sizes = np.diff(np.r_[starts, len(sid)])
    contacts = np.add.reduceat((y == 3).astype(int), starts)
    actions = np.add.reduceat((y > 0).astype(int), starts)
    idcg = 2 * CUMULATIVE[contacts.clip(0, 10)] + CUMULATIVE[actions.clip(0, 10)]
    return sizes, idcg


def ndcg10(sid, y, scores):
    sizes, ideal = groups(sid, y)
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    dcg = np.zeros(len(sizes))
    for size in np.unique(sizes):
        mask = sizes == size
        rows = starts[mask, None] + np.arange(size)
        order = np.argsort(-scores[rows], axis=1, kind="stable")[:, :10]
        gains = np.take_along_axis(y[rows], order, axis=1)
        dcg[mask] = (gains * DISCOUNT[:gains.shape[1]]).sum(axis=1)
    active = ideal > 0
    return float((dcg[active] / ideal[active]).mean()) if active.any() else None