"""Входные CSV, сохранение строковых ID и восстановление порядка шаблона."""

import base64
import gc
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq

from pack_submission import HEADER, INDEX_DTYPES, index_format, pack_submission

KEYS = ["search_id", "item_id"]
TEXT = ["query", "title"]
CODES = ["category", "location_id"]
COUNTS = ["user_known", "user_history_present", "user_views_7d", "user_item_views_7d",
          "user_logcat_views_7d"]
HISTORY = ["user_item_hours_since_view", "user_logcat_view_share_7d",
           "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
           "price_vs_user_logcat_median_7d"]
NUMBERS = ["pctr", "price", "item_age_days"] + HISTORY
FIELDS = ["day", "pctr", "price", "item_age_days"] + CODES + COUNTS + HISTORY


def sorted_rows(table, filename):
    """Возвращает перестановку по паре ключей, либо None, если порядок уже верен."""
    if not len(table):
        raise ValueError(f"{filename} пуст.")
    for name in KEYS:
        if table[name].null_count or pc.any(pc.equal(pc.utf8_trim_whitespace(table[name]), "")).as_py():
            raise ValueError(f"{filename}. Встречен пустой {name}.")
    a, b = [table[k].combine_chunks() for k in KEYS]
    same = pc.equal(a[:-1], a[1:])
    if pc.all(pc.or_(pc.less(a[:-1], a[1:]), pc.and_(same, pc.less(b[:-1], b[1:])))).as_py():
        return None
    order = pc.sort_indices(table.select(KEYS), sort_keys=[(k, "ascending") for k in KEYS])
    a, b = pc.take(a, order), pc.take(b, order)
    if pc.any(pc.and_(pc.equal(a[:-1], a[1:]), pc.equal(b[:-1], b[1:]))).as_py():
        raise ValueError(f"{filename}. Найдена повторяющаяся пара search_id, item_id.")
    return order


def load_table(path, train, codes_as_text=False):
    types = {k: pa.string() for k in KEYS + TEXT}
    types.update({k: pa.float32() for k in NUMBERS})
    types.update({k: pa.int32() for k in ["day"] + COUNTS + ["target"] + CODES})
    if codes_as_text:
        types.update({k: pa.string() for k in CODES})
    wanted = KEYS + FIELDS + TEXT + (["target"] if train else [])
    try:
        table = csv.read_csv(
            path,
            read_options=csv.ReadOptions(block_size=8 << 20),
            parse_options=csv.ParseOptions(newlines_in_values=True),
            convert_options=csv.ConvertOptions(column_types=types, strings_can_be_null=False),
        )
    except pa.ArrowInvalid as exc:
        if not codes_as_text:
            return load_table(path, train, True)
        raise ValueError(f"Ошибка чтения {path.name}. Проверьте разделитель и типы колонок. {exc}") from exc
    if len(set(table.column_names)) != table.num_columns:
        raise ValueError(f"{path.name}. Названия колонок должны быть уникальными.")
    required = KEYS + ["pctr"] + (["target"] if train else [])
    missing = [k for k in required if k not in table.column_names]
    if missing:
        raise ValueError(f"{path.name}. Нет обязательных колонок {', '.join(missing)}.")
    if not train and "target" in table.column_names and table["target"].null_count < len(table):
        raise ValueError("В test есть заполненный target. Проверьте, что выбраны правильные файлы.")
    absent = [k for k in wanted if k not in table.column_names]
    if absent:
        print(f"  {path.name} без дополнительных полей: {', '.join(absent)}", flush=True)
    for k in absent:
        default = "" if k in TEXT else (0 if k in CODES + ["day", "price", "item_age_days"] else None)
        if k in CODES and codes_as_text:
            default = "0"
        table = table.append_column(k, pa.repeat(pa.scalar(default, type=types[k]), len(table)))
    table = table.select(wanted)
    order = sorted_rows(table, path.name)
    if order is not None:
        table = table.take(order)
    if not train and not Path("template.parquet").exists():
        np.save("template_order.npy", np.arange(len(table)) if order is None else order.to_numpy())
    return table


def read_part(name, path, offset):
    table = load_table(path, name == "train")
    df = table.select([k for k in FIELDS + ["target"] if k in table.column_names]).to_pandas()
    if name == "train" and not df["target"].isin([0, 1, 3]).all():
        raise ValueError("Значения target должны быть 0, 1 или 3 без пропусков.")
    if df.day.isna().any():
        raise ValueError(f"{name}. В day есть пропуски.")
    if not df.pctr.between(0, 1).all():
        raise ValueError(f"{name}. Ожидается конечный pctr в диапазоне от 0 до 1 без пропусков.")
    for field in ["price", "item_age_days"]:
        values = df[field].to_numpy()
        if np.isinf(values).any() or (values < 0).any():
            raise ValueError(f"{name}. В {field} есть отрицательные или бесконечные значения.")
        df[field] = df[field].fillna(0).astype("float32")
    for field in COUNTS:
        df[field] = df[field].astype("float64")
    for field in HISTORY + COUNTS:
        if np.isinf(df[field].to_numpy()).any():
            raise ValueError(f"{name}. В {field} есть бесконечные значения.")
    ids = table["search_id"].combine_chunks()
    new_group = pc.not_equal(ids[:-1], ids[1:]).to_numpy(zero_copy_only=False)
    if np.any((np.diff(df.day.to_numpy()) != 0) & ~new_group):
        raise ValueError(f"{name}. У одной выдачи обнаружены разные дни.")
    df["sid"] = np.cumsum(np.r_[0, new_group], dtype="int32") + offset
    for key in ["item_id"] + TEXT:
        df[key] = pd.util.hash_array(table[key].to_numpy())
    pq.write_table(table.select(KEYS + TEXT), f"{name}.parquet", row_group_size=65536)
    print(f"  {name} — строк {len(df):,}, выдач {int(df.sid.iloc[-1]) + 1 - offset:,}", flush=True)
    return df


def prepare(files):
    sample = files.get("sample")
    if sample:
        template = csv.read_csv(
            sample,
            convert_options=csv.ConvertOptions(column_types={k: pa.string() for k in KEYS},
                                               include_columns=KEYS, strings_can_be_null=False),
        )
        order = sorted_rows(template, sample.name)
        np.save("template_order.npy", np.arange(len(template)) if order is None else order.to_numpy())
        pq.write_table(template, "template.parquet")
        del template
    train = read_part("train", files["train"], 0)
    test = read_part("test", files["test"], int(train.sid.iloc[-1]) + 1)
    if sample:
        template = pq.read_table("template.parquet")
        ordered = template.take(np.load("template_order.npy"))
        if not ordered.equals(pq.read_table("test.parquet", columns=KEYS)):
            raise ValueError("Пары в sample_submission и test различаются.")
        del template, ordered
    data = pd.concat([train, test], ignore_index=True)
    del train, test
    for key in CODES:
        if not pd.api.types.is_numeric_dtype(data[key]):
            data[key] = pd.factorize(data[key].astype("string"), sort=True)[0].astype("int32")
        else:
            data[key] = data[key].fillna(-1)
    days = np.unique(data.day[data.target.notna()])
    # В исходном наборе распределение pctr изменилось в последние два дня обучения.
    old = (data.day.to_numpy() < days[-2]) if len(days) > 2 else np.zeros(len(data), bool)
    np.save("old.npy", old)
    data.to_parquet("data.parquet", index=False)
    gc.collect()


def save_and_pack(scores, destination):
    """Выгрузка в порядке шаблона, упаковка по алгоритму курса и сверка каждого топа."""
    keys = pq.read_table("test.parquet", columns=KEYS)
    if scores.shape != (len(keys),) or not np.isfinite(scores).all():
        raise ValueError("Неверное число прогнозов или нечисловой score.")
    # template_order[i] задаёт место i-й отсортированной пары в исходном шаблоне.
    order = np.load("template_order.npy").astype("int64")
    template = (pq.read_table("template.parquet") if Path("template.parquet").is_file()
                else keys.take(np.argsort(order)))
    ss = keys["search_id"].combine_chunks()
    starts = np.r_[0, np.flatnonzero(pc.not_equal(ss[1:], ss[:-1]).to_numpy(zero_copy_only=False)) + 1, len(ss)]
    sizes = np.diff(starts)
    def positions(values):
        return np.concatenate([np.argsort(-values[i:j], kind="stable")[:10]
                               for i, j in zip(starts[:-1], starts[1:])])

    top = positions(scores)
    # Сохраняем компактный формат исходного ответа, если округление не меняет топ.
    rounded = np.round(scores, 10)
    if np.array_equal(top, positions(rounded)):
        scores = rounded
    out = np.empty(len(scores), dtype="float64")
    out[order] = scores
    path = destination / "submission.csv"
    simple_ids = all(pc.all(pc.match_substring_regex(keys[k], "^[A-Za-z0-9_-]+$")).as_py() for k in KEYS)
    # Отдельный заголовок сохраняет точные имена колонок и на более ранних версиях Arrow.
    opts = csv.WriteOptions(quoting_style="none" if simple_ids else "needed", include_header=False)
    with path.open("wb") as stream:
        stream.write(b"search_id,item_id,score\n")
        csv.write_csv(template.append_column("score", pa.array(out)), stream, write_options=opts)
    reloaded = csv.read_csv(path, convert_options=csv.ConvertOptions(
        column_types={"search_id": pa.string(), "item_id": pa.string(), "score": pa.float64()},
        strings_can_be_null=False), parse_options=csv.ParseOptions(newlines_in_values=True))
    if reloaded.column_names != KEYS + ["score"] or not template.equals(reloaded.select(KEYS)):
        raise ValueError("Ошибка проверки ключей в CSV.")
    actual = reloaded["score"].to_numpy()[order]
    if not np.isfinite(actual).all() or not np.allclose(actual, scores, rtol=1e-14, atol=1e-14):
        raise ValueError("После записи изменились значения score.")
    # Единственность и полное совпадение пар проверены при чтении данных.
    frame = keys.to_pandas()
    frame["score"] = actual
    packed = pack_submission(frame)
    del frame
    header, _, body = packed.splitlines()
    dtype = INDEX_DTYPES[index_format(sizes.max())]
    restored = np.frombuffer(zlib.decompress(base64.b64decode(body, validate=True)), dtype=dtype)
    if header != HEADER or not np.array_equal(top, restored):
        raise ValueError("Проверка позиций в упакованном файле не пройдена.")
    (destination / "submission-top10.txt").write_text(packed, encoding="ascii", newline="\n")
    print(f"  Проверка пройдена. Пар {len(keys):,}, выдач {len(sizes):,}, позиций {len(top):,}.", flush=True)