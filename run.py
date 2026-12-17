#!/usr/bin/env python3
"""Запуск одного или нескольких независимых наборов данных."""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
from contextlib import chdir
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parent
FILENAMES = {f"{stem}.csv{ext}": key
             for key, stem in [("train", "train"), ("test", "test"), ("sample", "sample_submission")]
             for ext in ["", ".gz"]}


@dataclass
class Dataset:
    name: str
    members: dict
    archive: Path | None = None

    def prepare(self, tmp):
        if self.archive is None:
            return {k: str(v) for k, v in self.members.items()}
        # Читаем только CSV, не разворачивая чужие пути и скрипты из ZIP.
        files = {}
        with ZipFile(self.archive) as source:
            for role, member in self.members.items():
                target = tmp / (role + (".csv.gz" if member.lower().endswith(".gz") else ".csv"))
                with source.open(member) as inp, target.open("xb") as out:
                    shutil.copyfileobj(inp, out, length=1 << 20)
                files[role] = str(target)
        return files


def discover(source):
    source = source.expanduser().resolve()
    if source.is_file() and source.name.lower() in FILENAMES:
        source = source.parent
    if not source.exists():
        raise ValueError(f"Файл или папка не найдены — {source}")
    grouped = {}
    if source.is_file():
        with ZipFile(source) as archive:
            members = [x.filename for x in archive.infolist() if not x.is_dir()]
    else:
        direct = [f for f in source.iterdir() if f.is_file()]
        if any(f.name.lower() in FILENAMES for f in direct):
            members = direct
        else:
            members = [p for p in source.rglob("*") if p.is_file() and p.name.lower() in FILENAMES]
    for member in members:
        p = PurePosixPath(member.replace("\\", "/")) if isinstance(member, str) else member
        if "__MACOSX" in p.parts or p.name.lower() not in FILENAMES:
            continue
        key = FILENAMES[p.name.lower()]
        group = grouped.setdefault(p.parent, {})
        if key in group:
            raise ValueError(f"Два файла {key} в {p.parent}. Оставьте одну версию CSV или CSV.GZ.")
        group[key] = member
    result = []
    for parent, group in sorted(grouped.items()):
        if "train" not in group and "test" not in group:
            continue
        if not {"train", "test"} <= group.keys():
            raise ValueError(f"В {parent} нужна пара train.csv и test.csv. Оба файла могут быть сжаты gzip.")
        if source.is_file():
            label = source.stem if len(grouped) == 1 else f"{source.stem} — {parent.name}"
            result.append(Dataset(label, group, source))
        else:
            result.append(Dataset(parent.name, group))
    if not result:
        raise ValueError(f"В {source} не найдены train.csv[.gz] и test.csv[.gz].")
    return result


def configure(threads):
    os.environ.update(OMP_NUM_THREADS=str(threads),
               PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", VECLIB_MAXIMUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    sys.dont_write_bytecode = True


def run_one(dataset, args):
    root = args.output.expanduser().resolve()
    root.mkdir(exist_ok=True, parents=True)
    label = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", dataset.name).strip(". ")[:80] or "dataset"
    print(f"\n=== {label} ===", flush=True)
    with tempfile.TemporaryDirectory(prefix=".ranking-", dir=root) as tmp_name:
        tmp = Path(tmp_name)
        files = {role: Path(path) for role, path in dataset.prepare(tmp).items()}
        answer = tmp / "answer"
        answer.mkdir()
        with chdir(tmp):
            from ranker.pipeline import train_and_save
            train_and_save(files, answer, threads=args.threads, validate=False)
        # Никогда не перезаписываем результаты предыдущего запуска.
        destination = root / label
        counter = 1
        while destination.exists():
            counter += 1
            destination = root / f"{label} ({counter})"
        answer.rename(destination)
    print(f"Готово — {destination}", flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path, help="ZIP, папка или файл train.csv[.gz]")
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "results",
                        help="Корневая папка результатов, по умолчанию results рядом с run.py")
    parser.add_argument("--threads", type=int, default=min(5, os.cpu_count() or 1),
                        help="Число потоков LightGBM")
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads должен быть положительным")
    if sys.platform != "linux":
        parser.error("Эта версия предназначена для облачной среды Linux. Откройте Ranking.ipynb в Colab.")
    configure(args.threads)
    inputs = args.inputs or [ROOT / "data"]
    failed = False
    seen = set()
    for source in inputs:
        try:
            datasets = discover(source)
        except (ValueError, OSError, BadZipFile) as exc:
            print(f"Ошибка чтения {source}. {exc}", file=sys.stderr)
            failed = True
            continue
        for dataset in datasets:
            key = (dataset.archive, dataset.members["train"])
            if key in seen:
                continue
            seen.add(key)
            try:
                run_one(dataset, args)
            except (RuntimeError, ValueError, OSError, ImportError, FloatingPointError, BadZipFile) as exc:
                print(f"Ошибка. {exc}", file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("Запуск остановлен.")