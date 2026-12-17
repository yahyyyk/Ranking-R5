"""Одна последовательность подготовки признаков, обучения и упаковки."""

import gc
import time

from . import context, data, features, lex, model, peers, text


def train_and_save(files, answer, threads, validate=False):
    """Каждый этап читает и пишет файлы только в рабочем каталоге одного набора."""
    start = time.monotonic()

    def stage(title, function, *args):
        print(f"[{time.monotonic() - start:5.0f} с] {title}", flush=True)
        result = function(*args)
        gc.collect()
        return result

    stage("Проверка ключей и входных таблиц", data.prepare, files)
    stage("Числовые признаки и история просмотров", features.build)
    stage("Сходство запросов и заголовков", text.build)
    stage("Повторные показы в пределах дня", context.build)
    stage("Взаимодействия признаков", features.derive)
    stage("Сравнение слов, чисел и фраз", lex.build)
    stage("Сравнение похожих объявлений", peers.build)
    scores = stage("Обучение и ранжирование", model.run, threads, validate)
    stage("Проверка CSV и упаковка топ-10", data.save_and_pack, scores, answer)
    print(f"Общее время {time.monotonic() - start:.1f} с", flush=True)