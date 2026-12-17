"""Загрузка данных и запуск из Google Colab. Модель находится в ranker/."""

from contextlib import chdir
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def from_disk(public_url, folder):
    api = "https://cloud-api.yandex.net/v1/disk/public/resources"
    import requests
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(max_retries=2))
    try:
        return _download(session, public_url, folder, api)
    finally:
        session.close()


def _download(session, public_url, folder, api):
    def info(path="", download=False):
        params = {"public_key": public_url.strip()}
        if path and path != "/":
            params["path"] = path
        if not download:
            params["limit"] = 100
        response = session.get(api + ("/download" if download else ""), params=params, timeout=40)
        response.raise_for_status()
        return response.json()

    def fetch(item, local_name):
        dst = folder / local_name
        temp = dst.with_suffix(dst.suffix + ".part")
        url = info(item.get("path", ""), download=True)["href"]
        if not url.startswith("https://"):
            raise ValueError("Ожидалась защищённая ссылка на загрузку.")
        print("Получаю", local_name, flush=True)
        checksum = hashlib.sha256()
        with session.get(url, stream=True, timeout=(20, 180)) as response:
            response.raise_for_status()
            with temp.open("wb") as stream:
                for block in response.iter_content(chunk_size=2**20):
                    stream.write(block)
                    checksum.update(block)
        if item.get("size") is not None and temp.stat().st_size != int(item["size"]):
            raise ValueError("Файл загрузился не полностью")
        if item.get("sha256") and checksum.hexdigest() != item["sha256"].lower():
            raise ValueError("Не совпала контрольная сумма")
        temp.replace(dst)
        return dst

    root = info()
    for _ in range(4):
        if root["type"] == "file":
            break
        items = root["_embedded"]["items"]
        by_name = {item["name"].lower():item for item in items if item["type"] == "file"}
        wanted = []
        for stem in ("train", "test", "sample_submission"):
            match = next((name for name in (stem + ".csv.gz", stem + ".csv") if name in by_name), None)
            if match:
                wanted.append(match)
        if len(wanted) >= 2 and wanted[0].startswith("train.") and wanted[1].startswith("test."):
            for name in wanted:
                fetch(by_name[name], name)
            return folder
        archives = [obj for name, obj in by_name.items() if name.endswith(".zip")]
        if len(archives) == 1:
            root = archives[0]
            break
        dirs = [obj for obj in items if obj["type"] == "dir"]
        if len(dirs) != 1:
            raise ValueError("Не удалось однозначно определить набор")
        root = info(dirs[0]["path"])
    if root["type"] == "file" and root["name"].lower().endswith(".zip"):
        return fetch(root, "dataset.zip")
    raise ValueError("Ожидался ZIP или папка из задания")


def inputs(location, directory):
    """Получить путь в облаке, ссылку на Яндекс Диск или ZIP через диалог Colab."""
    location = location.strip()
    if location.startswith("https://"):
        return [from_disk(location, directory)]
    if location:
        source = Path(location).expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(f"В среде Colab не найден путь {source}")
        return [source]

    from google.colab import files

    with chdir(directory):
        names = list(files.upload())
        if not names or not all(zipfile.is_zipfile(name) for name in names):
            raise ValueError("Выберите ZIP с данными, содержащий train и test.")
        return [Path(name).resolve() for name in names]


def command(args, root, env):
    """Показываем ход обучения в ячейке, включая ошибки дочернего процесса."""
    with subprocess.Popen([sys.executable, "-u", *args], cwd=root, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as proc:
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
            if proc.wait():
                raise RuntimeError(f"Не удалось выполнить {args[0]}. См. сообщение выше.")
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise


def environment(root):
    packages = root / ".packages"
    if not (packages / ".ready").is_file():
        print("Устанавливаю зависимости в каталог сеанса Colab", flush=True)
        with tempfile.TemporaryDirectory(dir=root) as folder:
            target = Path(folder) / "libs"
            command(["-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                     "--no-warn-conflicts", "--only-binary=:all:", "--target", str(target),
                     "-r", "requirements.txt"], root, os.environ.copy())
            (target / ".ready").touch()
            target.rename(packages)
    return dict(os.environ, PYTHONPATH=str(packages) + os.pathsep + os.getenv("PYTHONPATH", ""))


def train(root, location):
    source_dir = Path(tempfile.mkdtemp(dir=root, prefix="data-"))
    datasets = inputs(location, source_dir)
    destination = Path(tempfile.mkdtemp(dir=root, prefix="results-"))
    env = environment(root)
    command(["run.py", *map(str, datasets), "-o", str(destination)], root, env)
    answers = sorted(destination.glob("*/submission-top10.txt"))
    if not answers:
        raise RuntimeError("Обработка прервалась до создания результата.")
    for answer in answers:
        print("CSV", answer.with_name("submission.csv"))
        print("TXT", answer)
        print("SHA-256 TXT", hashlib.sha256(answer.read_bytes()).hexdigest())
    return answers


def download(answers):
    from google.colab import files

    if len(answers) == 1:
        files.download(str(answers[0]))
    else:
        archive = answers[0].parents[1] / "answers.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for path in answers:
                z.write(path, str(path.relative_to(archive.parent)))
        files.download(str(archive))