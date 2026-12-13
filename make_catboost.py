from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if not (HERE / "make_submission.py").exists():
    raise SystemExit("make_catboost.py должен лежать в одной папке с make_submission.py")
import importlib.util

_spec = importlib.util.spec_from_file_location("ms", HERE / "make_submission.py")
ms = importlib.util.module_from_spec(_spec)
sys.modules["ms"] = ms
_spec.loader.exec_module(ms)

try:
    from catboost import CatBoostRanker, Pool
except ImportError:
    raise SystemExit("Нужен catboost: pip install catboost")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=".")
    p.add_argument("--train", default=None)
    p.add_argument("--test", default=None)
    p.add_argument("--sample", default=None)
    p.add_argument("--out", default="submission_catboost.csv")
    p.add_argument("--valid-days", type=int, default=2)
    p.add_argument("--no-text", action="store_true")
    p.add_argument("--no-te", action="store_true")
    p.add_argument("--te-alpha", type=float, default=20.0)
    p.add_argument("--no-day", action="store_true")
    p.add_argument("--iterations", type=int, default=3000)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--depth", type=int, default=7)
    p.add_argument("--l2", type=float, default=3.0)
    p.add_argument("--no-refit", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    t0 = time.time()

    data_dir = Path(args.data_dir)
    train_path = Path(args.train) if args.train else data_dir / "train.csv.gz"
    test_path = Path(args.test) if args.test else data_dir / "test.csv.gz"
    sample_path = Path(args.sample) if args.sample else data_dir / "sample_submission.csv"
    for path in (train_path, test_path, sample_path):
        if not path.exists():
            raise SystemExit(f"Не найден файл: {path}. Запустите скрипт из папки с данными.")

    ms.log(f"читаю {train_path}")
    train_df = ms.load_csv(train_path)
    if "target" not in train_df.columns:
        raise SystemExit("В train нет колонки target")
    ms.log(f"train: {len(train_df):,} строк, {train_df['search_id'].nunique():,} выдач")
    ms.log(f"читаю {test_path}")
    test_df = ms.load_csv(test_path, columns=ms.RAW_COLS)
    sample_df = ms.load_csv(sample_path, columns=ms.ID_COLS)

    fp = ms.test_fingerprint(test_df[["search_id", "item_id"]])
    if fp == ms.EXPECTED_TEST_FINGERPRINT:
        ms.log("fingerprint теста совпадает с packed_sample_submission.csv — ок")

    te_tr = te_te = None
    if args.no_te:
        ms.log("target encoding отключён (--no-te)")
    else:
        ms.log(f"target encoding (alpha={args.te_alpha:g})")
        te_tr, te_te = ms.add_target_encoding(train_df, test_df, args.te_alpha, args.seed)

    ms.log("строю маппинг категорий и текстовый корпус (train+test)")
    mapping = ms.fit_category_mapping(train_df, test_df)
    text = None
    if args.no_text:
        ms.log("текстовые признаки отключены (--no-text)")
    else:
        try:
            text = ms.TextArtifact().fit(train_df, test_df)
            ms.log("текстовые признаки включены (TF-IDF косинус + нативные текстовые фичи CatBoost)")
        except ImportError:
            ms.log("scikit-learn не найден — TF-IDF косинуса не будет; нативные текстовые фичи остаются")
    catday_med = ms.fit_catday_price_median(train_df, test_df)

    ms.log("строю признаки train")
    X = ms.build_feature_matrix(train_df, mapping, text, catday_med)
    if te_tr is not None:
        X = pd.concat([X, te_tr], axis=1)
    if args.no_day and "day" in X.columns:
        X = X.drop(columns=["day"])
    y = train_df["target"].fillna(0).clip(0, 3).astype("int32")
    feature_cols = list(X.columns)
    ms.log(f"признаков: {len(feature_cols)} (всё приведено к float32 для экономии памяти)")

    cat_names = [c for c in ms.CATEG_COLS if c in X.columns]
    tr_idx, va_idx, split_info = ms.pick_split(train_df, args.valid_days, args.seed)
    tr_df = train_df.iloc[tr_idx].reset_index(drop=True)
    va_df = train_df.iloc[va_idx].reset_index(drop=True)
    X_tr = X.iloc[tr_idx].reset_index(drop=True).astype(np.float32)
    X_va = X.iloc[va_idx].reset_index(drop=True).astype(np.float32)
    for _x in (X_tr, X_va):   # CatBoost: категориальные фичи — целые числа, не float
        for c in cat_names:
            _x[c] = _x[c].astype(np.int64)
    ms.log(f"split: train {len(tr_df):,} / valid {len(va_df):,} строк ({split_info})")

    # нативные фичи CatBoost: текстовые (категориальные уже учтены выше)
    text_names = [c for c in ms.TEXT_COLS if c in train_df.columns] if not args.no_text else []

    def with_text(X_part: pd.DataFrame, part_df: pd.DataFrame) -> pd.DataFrame:
        """Добавляет сырые query/title (для нативных текстовых фич CatBoost)."""
        if not text_names:
            return X_part
        out = X_part.copy()
        for c in text_names:
            out[c] = part_df[c].fillna("").astype(str)
        return out

    X_tr = with_text(X_tr, tr_df)
    X_va = with_text(X_va, va_df)
    feature_cols_cb = feature_cols + text_names
    cat_idx = [feature_cols_cb.index(c) for c in cat_names]
    text_idx = [feature_cols_cb.index(c) for c in text_names]
    ms.log(f"cat_features: {cat_names}; text_features: {text_names}")

    def make_pool(frame_x: pd.DataFrame, labels=None, sids=None) -> Pool:
        return Pool(frame_x[feature_cols_cb], label=labels, group_id=sids,
                    cat_features=cat_idx, text_features=text_idx,
                    feature_names=feature_cols_cb)

    tr_pool = make_pool(X_tr, y.iloc[tr_idx].reset_index(drop=True).to_numpy(),
                        tr_df["search_id"].to_numpy())
    va_pool = make_pool(X_va, y.iloc[va_idx].reset_index(drop=True).to_numpy(),
                        va_df["search_id"].to_numpy())

    params = dict(iterations=args.iterations, learning_rate=args.lr, depth=args.depth,
                  l2_leaf_reg=args.l2, loss_function="YetiRank",
                  eval_metric="NDCG:top=10;type=Base",  # линейный gain = значение label
                  random_seed=args.seed, early_stopping_rounds=200, use_best_model=True,
                  verbose=200)
    ms.log(f"учу CatBoost YetiRank (ранний останов по NDCG@10 valid, eval_metric CatBoost)")
    model = CatBoostRanker(**params)
    model.fit(tr_pool, eval_set=va_pool)
    best_iter = model.get_best_iteration() + 1
    ms.log(f"лучшее дерево: {best_iter} из {model.tree_count_}")

    va_pred = np.asarray(model.predict(va_pool), dtype="float64")
    nd_model, nd_pctr = ms.evaluate(va_df, va_pred)
    ms.log(f"NDCG@10 valid (официальная метрика): модель {nd_model:.6f} | pctr {nd_pctr:.6f}")
    for d, nd_m, nd_p in ms.per_day_ndcg(va_df, va_pred):
        ms.log(f"  день {d:g}: модель {nd_m:.6f} | pctr {nd_p:.6f}"
               + ("  <-- модель проигрывает" if nd_m < nd_p else ""))

    valid_path = Path(args.out).with_name(Path(args.out).stem + "_valid.csv")
    pd.DataFrame({
        "search_id": va_df["search_id"].to_numpy(),
        "item_id": va_df["item_id"].to_numpy(),
        "day": va_df["day"].to_numpy(),
        "target": va_df["target"].to_numpy(),
        "pctr": va_df["pctr"].to_numpy() if "pctr" in va_df.columns else np.nan,
        "score": va_pred,
    }).to_csv(valid_path, index=False)
    ms.log(f"валидационные скоры: {valid_path} (используются make_stack.py)")

    ms.log("прогноз на test")
    X_test = ms.build_feature_matrix(test_df, mapping, text, catday_med)
    if te_te is not None:
        X_test = pd.concat([X_test, te_te], axis=1)
    if args.no_day and "day" in X_test.columns:
        X_test = X_test.drop(columns=["day"])
    X_test = X_test.astype(np.float32)
    for c in cat_names:
        X_test[c] = X_test[c].astype(np.int64)
    X_test = with_text(X_test.reset_index(drop=True), test_df)
    test_pool = make_pool(X_test.reset_index(drop=True))
    if args.no_refit:
        ms.log("--no-refit: прогноз валидационной моделью")
        scores = np.asarray(model.predict(test_pool), dtype="float64")
    else:
        ms.log(f"переобучаю на всех днях ({best_iter} деревьев)")
        X_full_cb = X.astype(np.float32).reset_index(drop=True)
        for c in cat_names:
            X_full_cb[c] = X_full_cb[c].astype(np.int64)
        X_full_cb = with_text(X_full_cb, train_df)
        full_pool = make_pool(X_full_cb,
                              y.to_numpy(), train_df["search_id"].to_numpy())
        full_model = CatBoostRanker(
            iterations=best_iter, learning_rate=args.lr, depth=args.depth,
            l2_leaf_reg=args.l2, loss_function="YetiRank", random_seed=args.seed,
            verbose=0, allow_writing_files=False)
        full_model.fit(full_pool)
        scores = np.asarray(full_model.predict(test_pool), dtype="float64")

    if len(sample_df) != len(test_df):
        raise SystemExit(f"Число строк sample ({len(sample_df)}) != test ({len(test_df)})")
    merged = sample_df[["search_id", "item_id"]].merge(
        test_df[["search_id", "item_id"]].assign(score=scores),
        on=["search_id", "item_id"], how="left", validate="one_to_one")
    if merged["score"].isna().any() or not np.isfinite(merged["score"].to_numpy()).all():
        raise SystemExit("Наборы пар различаются или score нечисловые")
    out_path = Path(args.out)
    merged.to_csv(out_path, index=False)
    ms.log(f"сохранено {out_path} ({len(merged):,} строк)")

    pack = next((c for c in (Path.cwd() / "pack_submission.py", data_dir / "pack_submission.py",
                             HERE / "pack_submission.py") if c.exists()), None)
    if pack:
        pack_out = out_path.with_name(out_path.stem + "-top10.txt")
        pack_out.unlink(missing_ok=True)
        ms.log(f"упаковка: python {pack} {out_path} --candidates {test_path} --output {pack_out}")
        subprocess.run([sys.executable, str(pack), str(out_path), "--candidates", str(test_path),
                        "--output", str(pack_out)], check=True)
    ms.log(f"готово за {time.time() - t0:.0f} c")


if __name__ == "__main__":
    main()
