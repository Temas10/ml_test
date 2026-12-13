from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_TEST_FINGERPRINT = "e67d5baccf816b64fcfcd41adbb07da8ddbd851b570cc7ddff737dcf96ea066c"

ID_COLS = ["search_id", "item_id"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_csv(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if columns is not None:
        wanted = set(columns)
        df = pd.read_csv(path, usecols=lambda c: c in wanted, dtype="string", keep_default_na=False)
    else:
        df = pd.read_csv(path, dtype="string", keep_default_na=False)
    for col in df.columns:
        if col in ("search_id", "item_id", "query", "title"):
            df[col] = df[col].astype("string")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def test_fingerprint(candidates: pd.DataFrame) -> str:
    import hashlib
    keys = candidates[["search_id", "item_id"]].sort_values(["search_id", "item_id"])
    digest = hashlib.sha256()
    for search_id, item_id in keys.itertuples(index=False, name=None):
        digest.update(f"{len(search_id)}:{search_id}{len(item_id)}:{item_id}".encode("utf-8"))
    return digest.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=".", help="папка с test.csv.gz и sample_submission.csv")
    p.add_argument("--test", default=None, help="путь к test.csv.gz (по умолчанию <data-dir>/test.csv.gz)")
    p.add_argument("--sample", default=None, help="путь к sample_submission.csv")
    p.add_argument("--out", default="submission.csv", help="куда писать submission.csv")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    test_path = Path(args.test) if args.test else data_dir / "test.csv.gz"
    sample_path = Path(args.sample) if args.sample else data_dir / "sample_submission.csv"
    for path in (test_path, sample_path):
        if not path.exists():
            raise SystemExit(f"Не найден файл: {path}. Запустите скрипт из папки с данными "
                             f"или укажите --test/--sample.")

    log(f"читаю {test_path}")
    test_df = load_csv(test_path, columns=ID_COLS + ["pctr"])
    sample_df = load_csv(sample_path, columns=ID_COLS)
    log(f"test: {len(test_df):,} строк, {test_df['search_id'].nunique():,} выдач; "
        f"sample: {len(sample_df):,} пар")

    fp = test_fingerprint(test_df[["search_id", "item_id"]])
    if fp == EXPECTED_TEST_FINGERPRINT:
        log("fingerprint теста совпадает с packed_sample_submission.csv — ок")
    else:
        log(f"ВНИМАНИЕ: fingerprint теста {fp} не совпадает с ожидаемым "
            f"{EXPECTED_TEST_FINGERPRINT} — возможно, другая версия test.csv.gz")

    if len(sample_df) != len(test_df):
        raise SystemExit(f"Число строк sample ({len(sample_df)}) != числу строк test ({len(test_df)})")
    if sample_df.duplicated(ID_COLS).any() or test_df.duplicated(ID_COLS).any():
        raise SystemExit("Повторяющиеся пары search_id,item_id")

    if "pctr" in test_df.columns and test_df["pctr"].notna().any():
        scores = test_df["pctr"].fillna(0.0).to_numpy()
        log("score = pctr")
    else:
        scores = np.zeros(len(test_df))
        log("в test нет pctr — score = 0 (сортировка по item_id)")

    merged = sample_df[["search_id", "item_id"]].merge(
        test_df[["search_id", "item_id"]].assign(score=scores),
        on=["search_id", "item_id"], how="left", validate="one_to_one")
    if merged["score"].isna().any():
        raise SystemExit("Наборы пар в sample_submission и test различаются")
    if not np.isfinite(merged["score"].to_numpy()).all():
        raise SystemExit("Обнаружены нечисловые/бесконечные score")

    out_path = Path(args.out)
    merged.to_csv(out_path, index=False)
    log(f"сохранено {out_path} ({len(merged):,} строк)")

    pack = next((c for c in (Path.cwd() / "pack_submission.py", data_dir / "pack_submission.py",
                             Path(__file__).resolve().parent / "pack_submission.py") if c.exists()), None)
    if pack:
        pack_out = out_path.with_name("submission-top10.txt")
        pack_out.unlink(missing_ok=True)  # pack_submission.py пишет файл с флагом "x"
        log(f"упаковка: python {pack} {out_path} --candidates {test_path} --output {pack_out}")
        subprocess.run([sys.executable, str(pack), str(out_path), "--candidates", str(test_path),
                        "--output", str(pack_out)], check=True)
    else:
        log("Затем упакуйте ответ командой (pack_submission.py из условия задачи):\n"
            f"  python pack_submission.py {out_path} --candidates {test_path} "
            f"--output submission-top10.txt")


if __name__ == "__main__":
    main()
