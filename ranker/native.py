"""Сборка текстовых признаков на удалённом CPU в каталоге текущего набора."""
import ctypes
import os
from pathlib import Path
import subprocess


def load(source, directory, entry):
    source = Path(source).with_suffix(".cpp")
    output = directory.resolve() / (source.stem + ".so")
    command = [os.environ.get("CXX", "c++"), "-shared", "-fPIC", "-O3",
               "-std=c++17", str(source), "-o", str(output)]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as error:
        raise RuntimeError("В облачной среде нужен компилятор C++17, например g++.") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Ошибка сборки {source.name}\n{error.stderr[-1200:]}") from error
    return getattr(ctypes.CDLL(str(output)), entry)