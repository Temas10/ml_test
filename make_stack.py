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
    raise SystemExit("make_stack.py должен лежать в одной папке с make_submission.py")
import importlib.util

_spec = importlib.util.spec_from_file_location("ms", HERE / "make_submission.py")
ms = importlib.util.module_from_spec(_spec)
sys.modules["ms"] = ms
_spec.loader.exec_module(ms)


def load_valid(path: Path, keys: set | None) -> pd.DataFrame:
    df = pd.read_csv(path, dtype="string", keep_default_na=False)
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    if df["score"].isna().any():
        raise SystemExit(f"{path}: нечисловые score")
    for c in ("target", "day", "pctr"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    kk = set(map(tuple, df[["search_id", "item_id"]].to_numpy()))
    if keys is None:
        if df.duplicated(["search_id", "item_id"]).any():
            raise SystemExit(f"{path}: повторяющиеся пары search_id,item_id")
    else:
        if kk != keys:
            raise SystemExit(f"{path}: наборы пар search_id,item_id не совпадают с первым файлом")
    # единый порядок строк по ключам — иначе позиционное сложение z-score разъедется
    return df.sort_values(["search_id", "item_id"], kind="mergesort").reset_index(drop=True)


def ndcg_of(frame: pd.DataFrame, scores_arr: np.ndarray) -> float:
    sc = pd.DataFrame({"search_id": frame["search_id"].to_numpy(),
                       "item_id": frame["item_id"].to_numpy(),
                       "score": scores_arr})
    return ms.official_ndcg10(frame[["search_id", "item_id", "target"]], sc)


def combine(z_list: list[np.ndarray], w: np.ndarray) -> np.ndarray:
    return np.sum([wi * zi for wi, zi in zip(w, z_list)], axis=0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--valid", nargs="+", required=True, help="*_valid.csv файлов моделей (2+)")
    p.add_argument("--test", nargs="+", required=True, help="submission-файлы тех же моделей, тот же порядок")
    p.add_argument("--out", default="submission_stack.csv")
    p.add_argument("--step", type=float, default=0.05, help="шаг сетки весов")
    p.add_argument("--candidates", default=None, help="файл кандидатов для упаковки (по умолчанию <data-dir>/test.csv.gz)")
    p.add_argument("--data-dir", default=".")
    args = p.parse_args()
    t0 = time.time()

    if len(args.valid) != len(args.test):
        raise SystemExit("Число файлов --valid и --test должно совпадать (тот же порядок)")
    if len(args.valid) < 2:
        raise SystemExit("Нужны минимум 2 модели")

    base = load_valid(Path(args.valid[0]), None)
    keys = set(map(tuple, base[["search_id", "item_id"]].to_numpy()))
    frames = [base] + [load_valid(Path(v), keys) for v in args.valid[1:]]
    if len(base) < 10_000:
        ms.log(f"внимание: валидация маленькая ({len(base):,} строк) — веса могут быть шумными")
    for f in frames[1:]:
        if "target" in f.columns and "target" in base.columns and \
                not np.allclose(f["target"].fillna(-1), base["target"].fillna(-1)):
            raise SystemExit("target в валидационных файлах расходится — файлы от разных сплитов")
    ms.log(f"валидация: {len(base):,} строк, {base['search_id'].nunique():,} выдач")

    sids = base["search_id"].to_numpy()
    z_list = [ms.zscore_within_search(f["score"].to_numpy(), sids) for f in frames]
    names = [Path(v).stem.replace("_valid", "") for v in args.valid]

    ref = {}
    for n, z in zip(names, z_list):
        ref[n] = ndcg_of(base, z)
        ms.log(f"одиночная {n}: NDCG@10 valid {ref[n]:.6f}")
    if "pctr" in base.columns and base["pctr"].notna().any():
        pctr_z = ms.zscore_within_search(np.nan_to_num(base["pctr"].to_numpy(), nan=0.0), sids)
        ref["pctr"] = ndcg_of(base, pctr_z)
        ms.log(f"бейзлайн pctr: NDCG@10 valid {ref['pctr']:.6f}")

    k = len(z_list)
    w = np.full(k, 1.0 / k)
    best = ndcg_of(base, combine(z_list, w))
    step = args.step
    for _ in range(3):
        improved = False
        for m in range(k):
            others = [i for i in range(k) if i != m]
            rest_sum = w[others].sum()
            for cand in np.arange(0.0, 1.0 + 1e-9, step):
                cand_w = w.copy()
                cand_w[m] = cand
                if rest_sum > 1e-12 and cand < 1.0 - 1e-12:
                    cand_w[others] = w[others] * (1.0 - cand) / rest_sum
                else:
                    cand_w[others] = 0.0
                nd = ndcg_of(base, combine(z_list, cand_w))
                if nd > best + 1e-12:
                    best, w, improved = nd, cand_w, True
        if not improved:
            break
    ms.log("веса стека: " + ", ".join(f"{n}={wi:.2f}" for n, wi in zip(names, w)))
    ms.log(f"NDCG@10 valid: стек {best:.6f} | лучшая одиночная {max(ref[n] for n in names):.6f}")

    if "day" in base.columns:
        combo_scores = combine(z_list, w)
        best_single_name = max(names, key=lambda n: ref[n])
        best_single_idx = names.index(best_single_name)
        for d, nd_m, nd_p in ms.per_day_ndcg(base, combo_scores):
            m_single = (base["day"] == d).to_numpy()
            frame_d = base.loc[m_single]
            sc_d = pd.DataFrame({"search_id": frame_d["search_id"].to_numpy(),
                                 "item_id": frame_d["item_id"].to_numpy(),
                                 "score": z_list[best_single_idx][m_single]})
            nd_single = ms.official_ndcg10(frame_d[["search_id", "item_id", "target"]], sc_d)
            verdict = "стек лучше" if nd_m > nd_single else "стек ПРОИГРЫВАЕТ"
            ms.log(f"  день {d:g}: стек {nd_m:.6f} | {best_single_name} {nd_single:.6f} ({verdict})")
        ms.log("правило: отправляйте стек только если он выигрывает лучшую одиночную на каждом дне")

    def load_test(path: str) -> pd.DataFrame:
        tdf = pd.read_csv(path, dtype="string", keep_default_na=False)
        tdf["score"] = pd.to_numeric(tdf["score"], errors="coerce")
        if tdf["score"].isna().any():
            raise SystemExit(f"{path}: нечисловые score")
        if tdf.duplicated(["search_id", "item_id"]).any():
            raise SystemExit(f"{path}: повторяющиеся пары search_id,item_id")
        return tdf.sort_values(["search_id", "item_id"], kind="mergesort").reset_index(drop=True)

    test0 = load_test(args.test[0])
    tests = [test0]
    for tp in args.test[1:]:
        tdf = load_test(tp)
        if set(map(tuple, tdf[["search_id", "item_id"]].to_numpy())) != \
                set(map(tuple, test0[["search_id", "item_id"]].to_numpy())):
            raise SystemExit(f"{tp}: наборы пар не совпадают с первым тестовым файлом")
        tests.append(tdf)
    t_sids = test0["search_id"].to_numpy()
    t_z = [ms.zscore_within_search(t["score"].to_numpy(), t_sids) for t in tests]
    final = combine(t_z, w)
    merged = test0[["search_id", "item_id"]].assign(score=final)
    if merged["score"].isna().any() or not np.isfinite(merged["score"].to_numpy()).all():
        raise SystemExit("итоговый score нечисловой")
    out_path = Path(args.out)
    merged.to_csv(out_path, index=False)
    ms.log(f"сохранено {out_path} ({len(merged):,} строк)")

    pack = next((c for c in (Path.cwd() / "pack_submission.py", Path(args.data_dir) / "pack_submission.py",
                             HERE / "pack_submission.py") if c.exists()), None)
    if pack:
        candidates = Path(args.candidates) if args.candidates else Path(args.data_dir) / "test.csv.gz"
        if not candidates.exists():
            raise SystemExit(f"Не найден файл кандидатов для упаковки: {candidates} (укажите --candidates)")
        pack_out = out_path.with_name(out_path.stem + "-top10.txt")
        pack_out.unlink(missing_ok=True)
        ms.log(f"упаковка: python {pack} {out_path} --candidates {candidates} --output {pack_out}")
        subprocess.run([sys.executable, str(pack), str(out_path), "--candidates", str(candidates),
                        "--output", str(pack_out)], check=True)
    ms.log(f"готово за {time.time() - t0:.0f} c")


if __name__ == "__main__":
    main()
