"""Проверка правил задачи и полного запуска на небольших искусственных наборах."""
import base64
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile
import zlib

import numpy as np
import pandas as pd

from pack_submission import HEADER, align_predictions, pack_submission
from ranker.metric import ndcg10

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["search_id", "item_id"]


class RankingTest(unittest.TestCase):
    def test_linear_gain_and_empty_groups(self):
        # Одна выдача с контактом, одна без действий, одна с открытием.
        ids = np.array([0, 0, 1, 1, 2])
        y = np.array([1, 3, 0, 0, 1])
        scores = np.array([4., 1., 9., 7., 2.])
        w = 1 / np.log2(3)
        expected = ((1 + 3 * w) / (3 + w) + 1) / 2
        self.assertAlmostEqual(ndcg10(ids, y, scores), expected)
        self.assertIsNone(ndcg10(ids, y * 0, scores))

    def test_cutoff_and_ties(self):
        ids = np.zeros(11, dtype=int)
        y = np.r_[np.zeros(10), 3]
        self.assertEqual(ndcg10(ids, y, np.zeros(11)), 0.)
        scores = pd.DataFrame({"search_id": ["1"] * 3, "item_id": ["2", "10", "01"],
                               "score": [0., 0., -1.]})
        header, _, payload = pack_submission(scores).splitlines()
        self.assertEqual(header, HEADER)
        # В лексикографическом порядке ключей индексы 01, 10, 2 равны 0, 1, 2.
        self.assertEqual(list(zlib.decompress(base64.b64decode(payload))), [1, 2, 0])

    def test_invalid_predictions(self):
        keys = pd.DataFrame({"search_id": ["01", "01"], "item_id": ["a", "b"]})
        for scores in [keys.assign(score=[1, np.inf]), keys.assign(score=[0, np.nan]),
                       keys.assign(item_id=["a", "a"], score=1),
                       keys.assign(item_id=["a", "c"], score=1), keys.iloc[:1].assign(score=1)]:
            with self.assertRaises(ValueError):
                align_predictions(keys, scores)

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            # У двух наборов разные размеры, форматы и порядок шаблона.
            archive = path / "example.zip"
            with ZipFile(archive, "w") as z:
                for name, count, suffix in [("alpha", 7, ".csv"), ("beta", 12, ".csv.gz")]:
                    folder = path / name
                    folder.mkdir()
                    for role, queries in [("train", 14), ("test", 3)]:
                        data = []
                        for i in range(queries):
                            for j in range(count):
                                row = dict(search_id=f"{role}{i:03d}", item_id=f"{j:03d}",
                                           pctr=.03 + .02*j, price=800+20*j,
                                           day=i%2 if role=="train" else 3,
                                           item_age_days=1.+i+j*.01, category=1,
                                           query="стол", title=f"стол {j}")
                                if role == "train":
                                    row["target"] = (3 if i%4==0 else 1) if j==i%count else 0
                                data.append(row)
                        frame = pd.DataFrame(data).sample(frac=1, random_state=517)
                        frame.to_csv(folder / (role+suffix), index=False)
                    sample = frame[KEYS].iloc[::-1].assign(score=0)
                    sample.to_csv(folder/"sample_submission.csv", index=False)
                    for file in folder.iterdir():
                        z.write(file, file.relative_to(path))
            results = path / "answers"
            run = subprocess.run([sys.executable, "run.py", str(archive), "-o", str(results),
                                  "--threads", "1"], cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(run.returncode, 0, (run.stdout + run.stderr)[-2500:])
            for name in ("alpha", "beta"):
                folder = results / f"example — {name}"
                sample = pd.read_csv(path/name/"sample_submission.csv", dtype=str)
                preds = pd.read_csv(folder/"submission.csv", dtype={k: str for k in KEYS})
                self.assertEqual(preds.columns.tolist(), KEYS + ["score"])
                self.assertTrue(sample[KEYS].equals(preds[KEYS]))
                self.assertTrue(np.isfinite(preds.score).all())
                self.assertEqual(pack_submission(preds), (folder/"submission-top10.txt").read_text())


if __name__ == "__main__":
    unittest.main()
