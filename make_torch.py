from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if not (HERE / "make_submission.py").exists():
    raise SystemExit("make_torch.py должен лежать в одной папке с make_submission.py")
import importlib.util

_spec = importlib.util.spec_from_file_location("ms", HERE / "make_submission.py")
ms = importlib.util.module_from_spec(_spec)
sys.modules["ms"] = ms
_spec.loader.exec_module(ms)

try:
    import torch
    import torch.nn as nn
except ImportError:
    raise SystemExit("Нужен torch: pip install torch (CPU-версии достаточно)")


def listnet_loss(scores: "torch.Tensor", gains: "torch.Tensor", mask: "torch.Tensor") -> "torch.Tensor":
    """ListNet top-1 с маскированием паддинга (иначе лосс учит пустые позиции)."""
    neg = -1e9
    log_p = torch.log_softmax(scores.masked_fill(~mask, neg), dim=1)
    q = torch.softmax(gains.masked_fill(~mask, neg).float(), dim=1)
    return -(q * log_p).sum(dim=1).mean()


class Ranker(nn.Module):
    def __init__(self, num_dim: int, n_items: int, emb_dim: int,
                 cat_dims: list[int], hidden: int, use_item: bool):
        super().__init__()
        self.use_item = use_item
        if use_item:
            self.item_emb = nn.Embedding(n_items, emb_dim)
        self.cat_embs = nn.ModuleList([nn.Embedding(d, 8) for d in cat_dims])
        in_dim = num_dim + (emb_dim if use_item else 0) + 8 * len(cat_dims)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, num, item, cats):
        parts = [num]
        if self.use_item:
            parts.append(self.item_emb(item))
        for emb, c in zip(self.cat_embs, cats):
            parts.append(emb(c))
        return self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=".")
    p.add_argument("--train", default=None)
    p.add_argument("--test", default=None)
    p.add_argument("--sample", default=None)
    p.add_argument("--out", default="submission_torch.csv")
    p.add_argument("--valid-days", type=int, default=2)
    p.add_argument("--no-text", action="store_true")
    p.add_argument("--no-te", action="store_true")
    p.add_argument("--te-alpha", type=float, default=20.0)
    p.add_argument("--no-day", action="store_true")
    p.add_argument("--no-item-emb", action="store_true", help="без эмбеддинга item_id (быстрая проверка)")
    p.add_argument("--emb-dim", type=int, default=16)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-searches", type=int, default=64, help="выдач в батче (строк = ~×33)")
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ms.log(f"устройство: {device}")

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

    te_tr = te_te = None
    if args.no_te:
        ms.log("target encoding отключён (--no-te)")
    else:
        ms.log(f"target encoding (alpha={args.te_alpha:g})")
        te_tr, te_te = ms.add_target_encoding(train_df, test_df, args.te_alpha, args.seed)

    ms.log("строю признаки (как в make_submission.py)")
    mapping = ms.fit_category_mapping(train_df, test_df)
    text = None
    if args.no_text:
        ms.log("текстовые признаки отключены (--no-text)")
    else:
        try:
            text = ms.TextArtifact().fit(train_df, test_df)
            ms.log("текстовые признаки включены")
        except ImportError:
            ms.log("scikit-learn не найден — без текстовых признаков")
    catday_med = ms.fit_catday_price_median(train_df, test_df)

    X = ms.build_feature_matrix(train_df, mapping, text, catday_med)
    if te_tr is not None:
        X = pd.concat([X, te_tr], axis=1)
    if args.no_day and "day" in X.columns:
        X = X.drop(columns=["day"])
    feature_cols = list(X.columns)
    y = train_df["target"].fillna(0).clip(0, 3)
    ms.log(f"признаков: {len(feature_cols)}")

    # числа: NaN -> 0, стандартизация по train (target не участвует)
    X_all = X.fillna(0.0).to_numpy(dtype=np.float32)
    mu = X_all.mean(axis=0)
    sd = np.clip(X_all.std(axis=0), 1e-6, None)
    X_all = (X_all - mu) / sd

    # коды item_id: общие для train+test; при огромном числе объявлений — хэш-бакеты
    items_all = pd.concat([train_df["item_id"], test_df["item_id"]]).fillna("NA").astype(str)
    codes, uniq = pd.factorize(items_all)
    n_items = len(uniq)
    buckets = 3_000_000
    hashed = False
    if n_items > buckets:
        hashed = True
        codes = items_all.map(lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16) % buckets).to_numpy()
        n_items = buckets
        ms.log(f"item_id: {len(uniq):,} уникальных > {buckets:,} — хэширую в {buckets:,} бакетов")
    item_tr = codes[:len(train_df)]
    item_te = codes[len(train_df):]
    cat_all = ms.build_categorical_features(pd.concat([train_df, test_df], ignore_index=True), mapping)
    # +1: код -1 (нет значения) -> 0, чтобы Embedding не получал отрицательные индексы
    cat1 = cat_all["category"].to_numpy().astype(np.int64) + 1
    cat2 = cat_all["location_id"].to_numpy().astype(np.int64) + 1
    cat_dims = [int(cat1.max()) + 1, int(cat2.max()) + 1]
    cat1_tr, cat2_tr = cat1[:len(train_df)], cat2[:len(train_df)]
    cat1_te, cat2_te = cat1[len(train_df):], cat2[len(train_df):]
    ms.log(f"item: {n_items:,} {'бакетов (хэш)' if hashed else 'уникальных'}; "
           f"category {cat_dims[0]:,}, location {cat_dims[1]:,}")

    tr_idx, va_idx, split_info = ms.pick_split(train_df, args.valid_days, args.seed)
    tr_df = train_df.iloc[tr_idx].reset_index(drop=True)
    va_df = train_df.iloc[va_idx].reset_index(drop=True)
    ms.log(f"split: train {len(tr_df):,} / valid {len(va_df):,} строк ({split_info})")

    def subset_arrays(df_sub: pd.DataFrame, idx: np.ndarray, item_codes: np.ndarray,
                      c1: np.ndarray, c2: np.ndarray):
        """Строки подмножества, отсортированные по search_id, + границы выдач."""
        sids = df_sub["search_id"].to_numpy()
        order = np.argsort(sids, kind="stable")
        s_sorted = sids[order]
        uniq_s, start, counts = np.unique(s_sorted, return_index=True, return_counts=True)
        num = X_all[idx][order]
        item = item_codes[idx][order]
        c1s, c2s = c1[idx][order], c2[idx][order]
        gains = y.to_numpy()[idx][order].astype(np.float32)
        return df_sub.iloc[order].reset_index(drop=True), num, item, c1s, c2s, gains, uniq_s, start, counts

    PAD = 0  # нулевая строка-заглушка добавляется к каждому массиву

    def batch_iter(uniq_s, start, counts, num, item, c1, c2, gains, shuffle: bool):
        """Батчи padded тензоров: (num, item, cat1, cat2, gains, mask)."""
        n_search = len(uniq_s)
        order_s = rng.permutation(n_search) if shuffle else np.arange(n_search)
        for b0 in range(0, n_search, args.batch_searches):
            sel = order_s[b0:b0 + args.batch_searches]
            rows = np.concatenate([np.arange(start[k], start[k] + counts[k]) for k in sel])
            sizes = counts[sel]
            L = int(sizes.max())
            B = len(sel)
            mat = np.full((B, L), len(num), dtype=np.int64)  # len(num) = индекс паддинга
            mask = np.zeros((B, L), dtype=bool)
            off = 0
            for bi, size in enumerate(sizes):
                mat[bi, :size] = rows[off:off + size]
                mask[bi, :size] = True
                off += size
            # +1 строка паддинга в каждом массиве
            num_t = torch.from_numpy(np.vstack([num, np.zeros((1, num.shape[1]), np.float32)]))[torch.from_numpy(mat).long()].view(B, L, -1)
            item_t = torch.from_numpy(np.append(item, PAD))[torch.from_numpy(mat).long()].view(B, L).long()
            c1_t = torch.from_numpy(np.append(c1, PAD))[torch.from_numpy(mat).long()].view(B, L).long()
            c2_t = torch.from_numpy(np.append(c2, PAD))[torch.from_numpy(mat).long()].view(B, L).long()
            g_t = torch.from_numpy(np.append(gains, 0.0).astype(np.float32))[torch.from_numpy(mat).long()].view(B, L)
            m_t = torch.from_numpy(mask)
            yield num_t.to(device), item_t.to(device), c1_t.to(device), c2_t.to(device), g_t.to(device), m_t.to(device)

    model = Ranker(len(feature_cols), n_items, args.emb_dim, cat_dims,
                   args.hidden, use_item=not args.no_item_emb).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    ms.log(f"параметров: {sum(mm.numel() for mm in model.parameters()):,}; "
           f"batch = {args.batch_searches} выдач")

    va_s = subset_arrays(va_df, va_idx, item_tr, cat1_tr, cat2_tr)
    va_df_s = va_s[0]  # строки в порядке сортировки по search_id — ровно как предсказания
    tr_s = subset_arrays(tr_df, tr_idx, item_tr, cat1_tr, cat2_tr)

    def predict_subset(sub, with_grad: bool = False) -> np.ndarray:
        _, num, item, c1, c2, _, uniq_s, start, counts = sub
        model.eval() if not with_grad else model.train()
        out = []
        ctx = torch.enable_grad() if with_grad else torch.no_grad()
        with ctx:
            for *tensors, m_t in batch_iter(uniq_s, start, counts, num, item, c1, c2,
                                            np.zeros(len(num)), shuffle=False):
                sc = model(tensors[0], tensors[1], [tensors[2], tensors[3]])
                out.append(sc[m_t].detach().cpu().numpy() if not with_grad else sc[m_t])
        return np.concatenate(out) if out else np.zeros(0)

    nd_pctr = ms.evaluate(va_df_s, va_df_s["pctr"].to_numpy() if "pctr" in va_df_s.columns
                          else np.zeros(len(va_df_s)))[1]
    ms.log(f"бейзлайн pctr на valid: {nd_pctr:.6f}")
    best_nd, best_state, bad = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, seen = 0.0, 0
        _, num, item, c1, c2, gains, uniq_s, start, counts = tr_s
        for num_t, item_t, c1_t, c2_t, g_t, m_t in batch_iter(
                uniq_s, start, counts, num, item, c1, c2, gains, shuffle=True):
            opt.zero_grad()
            scores = model(num_t, item_t, [c1_t, c2_t])
            loss = listnet_loss(scores, g_t, m_t)
            loss.backward()
            opt.step()
            tot += float(loss) * m_t.sum().item()
            seen += int(m_t.sum().item())
        va_pred = predict_subset(va_s)
        nd = ms.evaluate(va_df_s, va_pred)[0]
        marker = ""
        if nd > best_nd:
            best_nd, bad = nd, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            marker = "  <-- лучший"
        else:
            bad += 1
        ms.log(f"эпоха {epoch}: loss {tot / max(seen, 1):.5f} | NDCG@10 valid {nd:.6f} "
               f"(лучший {best_nd:.6f}, pctr {nd_pctr:.6f}){marker}")
        if bad >= args.patience:
            ms.log(f"ранний останов: {args.patience} эпох без улучшения")
            break
    if best_state is not None:
        model.load_state_dict(best_state)

    ms.log("прогноз valid и test лучшей моделью")
    va_pred = predict_subset(va_s)
    nd_model, _ = ms.evaluate(va_df_s, va_pred)
    ms.log(f"NDCG@10 valid (официальная метрика): модель {nd_model:.6f} | pctr {nd_pctr:.6f}")
    for d, nd_m, nd_p in ms.per_day_ndcg(va_df_s, va_pred):
        ms.log(f"  день {d:g}: модель {nd_m:.6f} | pctr {nd_p:.6f}"
               + ("  <-- модель проигрывает" if nd_m < nd_p else ""))
    valid_path = Path(args.out).with_name(Path(args.out).stem + "_valid.csv")
    pd.DataFrame({
        "search_id": va_df_s["search_id"].to_numpy(),
        "item_id": va_df_s["item_id"].to_numpy(),
        "day": va_df_s["day"].to_numpy(),
        "target": va_df_s["target"].to_numpy(),
        "pctr": va_df_s["pctr"].to_numpy() if "pctr" in va_df_s.columns else np.nan,
        "score": va_pred,
    }).to_csv(valid_path, index=False)
    ms.log(f"валидационные скоры: {valid_path} (используются make_stack.py)")

    X_test = ms.build_feature_matrix(test_df, mapping, text, catday_med)
    if te_te is not None:
        X_test = pd.concat([X_test, te_te], axis=1)
    if args.no_day and "day" in X_test.columns:
        X_test = X_test.drop(columns=["day"])
    X_test = (X_test.fillna(0.0).to_numpy(dtype=np.float32) - mu) / sd
    test_df_sorted = test_df.reset_index(drop=True)
    te_s = subset_arrays(test_df_sorted, np.arange(len(test_df_sorted)), item_te, cat1_te, cat2_te)
    test_pred = predict_subset(te_s)
    _, _, _, _, _, _, uniq_s, start, counts = te_s
    rows_sorted = np.concatenate([np.arange(start[k], start[k] + counts[k]) for k in range(len(uniq_s))])
    merged = test_df_sorted.iloc[rows_sorted][["search_id", "item_id"]].assign(score=test_pred)
    if len(sample_df) != len(test_df) or not np.isfinite(merged["score"].to_numpy()).all():
        raise SystemExit("Число строк sample != test или score нечисловые")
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
