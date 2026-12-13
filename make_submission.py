from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
except ImportError:
    raise SystemExit("Нужен lightgbm: pip install lightgbm")

EXPECTED_TEST_FINGERPRINT = "e67d5baccf816b64fcfcd41adbb07da8ddbd851b570cc7ddff737dcf96ea066c"

ID_COLS = ["search_id", "item_id"]
TEXT_COLS = ["query", "title"]
CATEG_COLS = ["category", "location_id"]
NUM_COLS = [
    "day", "price", "item_age_days", "pctr",
    "user_known", "user_history_present",
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
    "user_logcat_view_share_7d", "user_item_hours_since_view",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
RAW_COLS = ID_COLS + TEXT_COLS + CATEG_COLS + NUM_COLS
EPS = 1e-9

TE_KEYS = ("item_id", "category", "location_id", "cat_x_loc")
TE_SUFFIX = {"item_id": "item", "category": "cat", "location_id": "loc", "cat_x_loc": "catloc"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_csv(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """csv/csv.gz; id и текст — строго строками, числа — через to_numeric."""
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
    keys = candidates[["search_id", "item_id"]].sort_values(["search_id", "item_id"])
    digest = hashlib.sha256()
    for search_id, item_id in keys.itertuples(index=False, name=None):
        digest.update(f"{len(search_id)}:{search_id}{len(item_id)}:{item_id}".encode("utf-8"))
    return digest.hexdigest()


def official_ndcg10(labels: pd.DataFrame, scores: pd.DataFrame) -> float:
    """Точная реализация метрики из условия.

    Сортировка внутри выдачи: score по убыванию, при равенстве — item_id по возрастанию.
    Вклад объявления на позиции i (с 1): target / log2(i+1); учитываются первые 10 позиций.
    NDCG = DCG / IDCG (IDCG — при сортировке по убыванию target). Среднее берётся только
    по выдачам, где хотя бы один target > 0, каждая выдача с весом 1.
    """
    lab = labels[["search_id", "item_id", "target"]].copy()
    lab["target"] = pd.to_numeric(lab["target"], errors="coerce").fillna(0.0)
    merged = lab.merge(scores[["search_id", "item_id", "score"]], on=["search_id", "item_id"],
                       how="inner", validate="one_to_one")
    if merged.empty:
        return 0.0

    ranked = merged.sort_values(["search_id", "score", "item_id"],
                                ascending=[True, False, True], kind="mergesort")
    pos = ranked.groupby("search_id", sort=False).cumcount().to_numpy() + 1
    gain = ranked["target"].to_numpy() * (pos <= 10) / np.log2(pos + 1.0)
    dcg = pd.DataFrame({"search_id": ranked["search_id"].to_numpy(), "gain": gain}) \
        .groupby("search_id", sort=False)["gain"].sum()

    ideal = lab.sort_values(["search_id", "target"], ascending=[True, False], kind="mergesort")
    ipos = ideal.groupby("search_id", sort=False).cumcount().to_numpy() + 1
    igain = ideal["target"].to_numpy() * (ipos <= 10) / np.log2(ipos + 1.0)
    idcg = pd.DataFrame({"search_id": ideal["search_id"].to_numpy(), "gain": igain}) \
        .groupby("search_id", sort=False)["gain"].sum()

    eligible = idcg[idcg > 0].index
    if len(eligible) == 0:
        return 0.0
    ndcg = dcg.reindex(eligible).fillna(0.0) / idcg.reindex(eligible)
    return float(ndcg.mean())


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """Колонка или NaN-заглушка, если её нет в файле."""
    if name in df.columns:
        return df[name]
    return pd.Series(np.nan, index=df.index, dtype="float64")


def _num_key(df: pd.DataFrame, col: str) -> pd.Series:
    """Числовой id -> строковый ключ (стабильно между train и test)."""
    return pd.to_numeric(df[col], errors="coerce").fillna(-1).astype("int64").astype(str)


def _key_series(df: pd.DataFrame, key: str) -> pd.Series:
    if key == "cat_x_loc":
        return _num_key(df, "category") + "|" + _num_key(df, "location_id")
    if key == "item_id":
        return df["item_id"].fillna("NA").astype(str)
    return _num_key(df, key)


def _has_key(df: pd.DataFrame, key: str) -> bool:
    if key == "cat_x_loc":
        return "category" in df.columns and "location_id" in df.columns
    return key in df.columns


def build_base_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    out["day"] = _col(df, "day")
    price = _col(df, "price").clip(lower=0)
    age = _col(df, "item_age_days").clip(lower=0)
    out["log_price"] = np.log1p(price)
    out["item_age_days"] = age
    out["log_item_age_days"] = np.log1p(age)

    pctr = _col(df, "pctr").clip(0.0, 1.0)
    out["pctr"] = pctr
    out["pctr_log"] = np.log1p(pctr)
    out["pctr_logit"] = np.log((pctr + 1e-6) / (1.0 - pctr + 1e-6)).clip(-12, 12)
    out["pctr_missing"] = _col(df, "pctr").isna().astype("float64")

    work = pd.DataFrame(index=df.index)
    work["search_id"] = df["search_id"]
    work["pctr"] = pctr
    work["log_price"] = out["log_price"]
    work["log_item_age_days"] = out["log_item_age_days"]
    g = work.groupby("search_id", sort=False)
    pctr_max = g["pctr"].transform("max")
    pctr_mean = g["pctr"].transform("mean")
    pctr_std = g["pctr"].transform("std")
    out["pctr_rank_pct"] = g["pctr"].rank(pct=True, method="average")
    out["pctr_minus_max"] = pctr_max - pctr
    out["pctr_ratio_to_max"] = pctr / (pctr_max + EPS)
    out["pctr_minus_mean"] = pctr - pctr_mean
    out["pctr_z"] = out["pctr_minus_mean"] / (pctr_std + EPS)
    out["log_price_rank_pct"] = g["log_price"].rank(pct=True, method="average")
    out["log_price_vs_search_median"] = out["log_price"] - g["log_price"].transform("median")
    out["log_price_vs_search_max"] = out["log_price"] - g["log_price"].transform("max")
    out["log_age_rank_pct"] = g["log_item_age_days"].rank(pct=True, method="average")
    out["search_size"] = g["search_id"].transform("size").astype("float64")

    for col, name in (("category", "category_freq"), ("location_id", "location_freq")):
        if col in df.columns:
            out[name] = df[col].map(df[col].value_counts())
        else:
            out[name] = np.nan
    if "category" in df.columns and "location_id" in df.columns:
        cross = _num_key(df, "category") + "|" + _num_key(df, "location_id")
        out["cat_x_loc_freq"] = cross.map(cross.value_counts()).astype("float64")
    else:
        out["cat_x_loc_freq"] = np.nan

    for col in ("user_known", "user_history_present",
                "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
                "user_logcat_view_share_7d", "user_item_hours_since_view",
                "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
                "price_vs_user_logcat_median_7d"):
        out[col] = _col(df, col)
    for col in ("user_views_7d", "user_item_views_7d", "user_logcat_views_7d"):
        out[col + "_log1p"] = np.log1p(out[col].clip(lower=0))
    out["user_item_hours_since_view"] = out["user_item_hours_since_view"].clip(upper=168)
    out["user_logcat_hours_since_view"] = out["user_logcat_hours_since_view"].clip(upper=168)
    out["price_vs_user_logcat_median_7d"] = out["price_vs_user_logcat_median_7d"].clip(-10, 10)
    out["pctr_x_user_item_views"] = out["pctr_log"] * out["user_item_views_7d_log1p"].fillna(0)

    uiv = out["user_item_views_7d"]
    out["user_item_seen_flag"] = (uiv.fillna(0) > 0).astype("float64").where(uiv.notna())
    uih = out["user_item_hours_since_view"]
    out["user_item_seen_24h"] = (uih < 24).astype("float64").where(uih.notna())
    ulh = out["user_logcat_hours_since_view"]
    out["user_logcat_seen_24h"] = (ulh < 24).astype("float64").where(ulh.notna())

    query = _col(df, "query").fillna("").str.lower().astype("string")
    title = _col(df, "title").fillna("").str.lower().astype("string")
    out["has_query"] = (query.str.len() > 0).astype("float64")
    out["has_title"] = (title.str.len() > 0).astype("float64")
    out["title_has_hidden"] = title.str.contains("[скрыто]", regex=False).astype("float64")
    out["query_len_chars"] = query.str.len().astype("float64")
    out["query_len_words"] = query.str.count(" ").add(1).where(out["has_query"] > 0, 0).astype("float64")
    out["title_len_chars"] = title.str.len().astype("float64")
    out["title_len_words"] = title.str.count(" ").add(1).where(out["has_title"] > 0, 0).astype("float64")

    q_list = query.to_numpy(dtype=object)
    t_list = title.to_numpy(dtype=object)
    overlap = np.empty(len(df), dtype="float64")
    contains = np.empty(len(df), dtype="float64")
    for i, (q, t) in enumerate(zip(q_list, t_list)):
        qset = set(q.split()) - {""}
        if qset:
            tset = set(t.split())
            overlap[i] = len(qset & tset) / len(qset)
            contains[i] = float((" " + q + " ") in (" " + t + " "))
        else:
            overlap[i] = 0.0
            contains[i] = 0.0
    out["query_title_word_overlap"] = overlap
    out["title_contains_query"] = contains
    return out


def fit_category_mapping(*frames: pd.DataFrame) -> dict[str, dict]:
    """Коды category/location_id по объединению train+test — одинаковые в обоих файлах."""
    mapping: dict[str, dict] = {}
    for col in CATEG_COLS:
        values = pd.concat([f[col] for f in frames if col in f.columns], ignore_index=True)
        mapping[col] = {v: i for i, v in enumerate(values.dropna().unique())}
    return mapping


def build_categorical_features(df: pd.DataFrame, mapping: dict[str, dict]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in CATEG_COLS:
        if col in df.columns:
            out[col] = df[col].map(mapping[col]).fillna(-1).astype("int32")
        else:
            out[col] = np.int32(-1)
    return out


class TextArtifact:
    """TF-IDF (char_wb 2-4) косинус между query и title одной строки. Без target."""

    def __init__(self, max_features: int = 150_000):
        self.max_features = max_features
        self.vec = None  # TfidfVectorizer

    def _prep(self, df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        q = _col(df, "query").fillna("").str.lower().astype("string")
        t = _col(df, "title").fillna("").str.lower().astype("string")
        return q, t

    def fit(self, *frames: pd.DataFrame) -> "TextArtifact":
        from sklearn.feature_extraction.text import TfidfVectorizer
        parts = []
        for f in frames:
            q, t = self._prep(f)
            parts.append(q[q.str.len() > 0])
            parts.append(t[t.str.len() > 0])
        corpus = pd.concat(parts, ignore_index=True)
        if corpus.empty:
            self.vec = None
            return self
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                                   max_features=self.max_features, sublinear_tf=True)
        self.vec.fit(corpus)
        return self

    def transform(self, df: pd.DataFrame, chunk: int = 200_000) -> np.ndarray:
        if self.vec is None:
            return np.zeros(len(df), dtype="float32")
        q, t = self._prep(df)
        res = np.zeros(len(df), dtype="float32")
        for start in range(0, len(df), chunk):
            sl = slice(start, min(start + chunk, len(df)))
            Q = self.vec.transform(q.iloc[sl])
            T = self.vec.transform(t.iloc[sl])
            res[sl] = np.asarray(Q.multiply(T).sum(axis=1)).ravel()
        return res


def fit_catday_price_median(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """Медиана log-цены по (категория, день) на train+test — price не target, утечки нет."""
    if "category" not in train_df.columns:
        return None
    parts = []
    for df in (train_df, test_df):
        parts.append(pd.DataFrame({
            "cat": _num_key(df, "category"),
            "day": df["day"],
            "lp": np.log1p(_col(df, "price").clip(lower=0)),
        }))
    comb = pd.concat(parts, ignore_index=True).dropna(subset=["day"])
    if comb.empty:
        return None
    med = comb.groupby(["cat", "day"], sort=False)["lp"].median().reset_index()
    return med.rename(columns={"lp": "med"})


def build_feature_matrix(df: pd.DataFrame, mapping: dict[str, dict],
                         text: TextArtifact | None,
                         catday_med: pd.DataFrame | None = None) -> pd.DataFrame:
    base = build_base_features(df)
    cats = build_categorical_features(df, mapping)
    parts = [base, cats]
    if text is not None:
        cos = pd.Series(text.transform(df), index=df.index)
        parts.append(pd.DataFrame({
            "query_title_tfidf_cos": cos,
            "pctr_log_x_text_cos": base["pctr_log"] * cos,
        }, index=df.index))
    if catday_med is not None:
        key = pd.DataFrame({"cat": _num_key(df, "category"), "day": df["day"]})
        med = key.merge(catday_med, on=["cat", "day"], how="left")["med"].to_numpy()
        parts.append(pd.DataFrame(
            {"log_price_vs_catday_median": base["log_price"].to_numpy() - med},
            index=df.index))
    return pd.concat(parts, axis=1)

def _periods(train_df: pd.DataFrame, seed: int) -> np.ndarray:
    """«Периоды» для OOF: день показа; если дней нет/один — 5 случайных фолдов по выдачам."""
    day = train_df["day"]
    if day.dropna().nunique() >= 2:
        return day.to_numpy()
    rng = np.random.default_rng(seed)
    searches = pd.unique(train_df["search_id"])
    fold = pd.Series(rng.integers(0, 5, size=len(searches)).astype(float), index=searches)
    return train_df["search_id"].map(fold).to_numpy()


def add_target_encoding(train_df: pd.DataFrame, test_df: pd.DataFrame,
                        alpha: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Сглаженный TE по 4 ключам: средний target и доля контактов (target>=3).

    train: для каждой строки статистика строго по дням < её дня (OOF, без утечки);
    в первый день истории нет — NaN (LightGBM обрабатывает сам).
    test:  статистика по всему train (тестовый период идёт после train).
    """
    y = train_df["target"].fillna(0).clip(0, 3)
    period = _periods(train_df, seed)
    has_period = ~pd.isna(period)
    out_tr = pd.DataFrame(index=train_df.index)
    out_te = pd.DataFrame(index=test_df.index)

    for key in TE_KEYS:
        if not _has_key(train_df, key):
            log(f"  TE: ключ {key} пропущен (нет колонки)")
            continue
        suffix = TE_SUFFIX[key]
        k_tr_all = _key_series(train_df, key).to_numpy()
        k_te = _key_series(test_df, key).to_numpy()

        t = pd.DataFrame({"k": k_tr_all[has_period], "d": period[has_period],
                          "y": y.to_numpy()[has_period]})
        agg = t.groupby(["k", "d"], sort=False)["y"].agg(
            cnt="count", sum_t="sum", sum_c=lambda s: float((s >= 3).sum())).reset_index()
        agg = agg.sort_values(["k", "d"], kind="mergesort")
        gk = agg.groupby("k", sort=False)
        agg["ex_cnt"] = gk["cnt"].cumsum() - agg["cnt"]     # строго до текущего дня
        agg["ex_t"] = gk["sum_t"].cumsum() - agg["sum_t"]
        agg["ex_c"] = gk["sum_c"].cumsum() - agg["sum_c"]

        daily = t.groupby("d", sort=False)["y"].agg(
            cnt="count", sum_t="sum", sum_c=lambda s: float((s >= 3).sum())).reset_index()
        daily = daily.sort_values("d", kind="mergesort")
        cum_cnt = daily["cnt"].cumsum() - daily["cnt"]
        prior = pd.DataFrame({
            "d": daily["d"],
            "gm": (daily["sum_t"].cumsum() - daily["sum_t"]) / cum_cnt.replace(0, np.nan),
            "gc": (daily["sum_c"].cumsum() - daily["sum_c"]) / cum_cnt.replace(0, np.nan),
        })
        agg = agg.merge(prior, on="d", how="left")
        agg["te_gain"] = (agg["ex_t"] + alpha * agg["gm"]) / (agg["ex_cnt"] + alpha)
        agg["te_contact"] = (agg["ex_c"] + alpha * agg["gc"]) / (agg["ex_cnt"] + alpha)
        agg["te_cnt_log"] = np.log1p(agg["ex_cnt"])

        rows = pd.DataFrame({"k": k_tr_all, "d": period, "rid": np.arange(len(train_df))})
        vals = rows.dropna(subset=["d"]).merge(
            agg[["k", "d", "te_gain", "te_contact", "te_cnt_log"]], on=["k", "d"], how="left")
        vals = vals.sort_values("rid")
        for src, dst in (("te_gain", "gain"), ("te_contact", "contact"), ("te_cnt_log", "cnt_log")):
            s = pd.Series(np.nan, index=train_df.index)
            s.iloc[vals["rid"].to_numpy()] = vals[src].to_numpy()
            out_tr[f"te_{suffix}_{dst}"] = s.astype("float32").to_numpy()

        gm_full = float(y.mean())
        gc_full = float((y >= 3).mean())
        full = pd.DataFrame({"k": k_tr_all, "y": y.to_numpy()}).groupby("k", sort=False)["y"].agg(
            cnt="count", sum_t="sum", sum_c=lambda s: float((s >= 3).sum())).reset_index()
        full["gain"] = (full["sum_t"] + alpha * gm_full) / (full["cnt"] + alpha)
        full["contact"] = (full["sum_c"] + alpha * gc_full) / (full["cnt"] + alpha)
        full["cnt_log"] = np.log1p(full["cnt"])
        vals_te = pd.DataFrame({"k": k_te, "rid": np.arange(len(test_df))}).merge(
            full[["k", "gain", "contact", "cnt_log"]], on="k", how="left")
        vals_te = vals_te.sort_values("rid")
        out_te[f"te_{suffix}_gain"] = vals_te["gain"].fillna(gm_full).astype("float32").to_numpy()
        out_te[f"te_{suffix}_contact"] = vals_te["contact"].fillna(gc_full).astype("float32").to_numpy()
        out_te[f"te_{suffix}_cnt_log"] = vals_te["cnt_log"].fillna(0.0).astype("float32").to_numpy()

    return out_tr, out_te

def group_sorted(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series):
    """Сортировка по search_id + размеры групп для LightGBM."""
    order = df["search_id"].sort_values(kind="mergesort").index
    df_sorted = df.loc[order]
    X_sorted = X.loc[order]
    y_sorted = y.loc[order]
    groups = df_sorted.groupby("search_id", sort=False).size().to_numpy()
    return df_sorted, X_sorted, y_sorted, groups


def pick_split(train_df: pd.DataFrame, valid_days: int, seed: int):
    """Валидация на последних днях (целиком выдачами); при невозможности — случайный сплит."""
    day_of_search = train_df.groupby("search_id")["day"].transform("min")
    days = sorted(train_df["day"].dropna().unique())
    if len(days) > valid_days:
        last_days = days[-valid_days:]
        mask = day_of_search.isin(last_days).to_numpy()
        if mask.any() and (~mask).any():
            tr, va = np.where(~mask)[0], np.where(mask)[0]
            if (train_df["target"].to_numpy()[va] > 0).any():
                return tr, va, f"дни < {last_days[0]} vs дни {list(map(int, last_days))}"
    rng = np.random.default_rng(seed)
    searches = train_df["search_id"].unique()
    va_searches = rng.choice(searches, size=max(1, int(0.1 * len(searches))), replace=False)
    mask = train_df["search_id"].isin(va_searches).to_numpy()
    return np.where(~mask)[0], np.where(mask)[0], "случайный сплит 90/10 по выдачам"


def evaluate(frame: pd.DataFrame, scores_arr: np.ndarray) -> tuple[float, float]:
    """NDCG@10 модели и pctr-бейзлайна на одном и том же наборе строк."""
    labels = frame[["search_id", "item_id", "target"]]
    sc = pd.DataFrame({"search_id": frame["search_id"].to_numpy(),
                       "item_id": frame["item_id"].to_numpy(),
                       "score": scores_arr})
    nd_model = official_ndcg10(labels, sc)
    if "pctr" in frame.columns:
        pctr = np.nan_to_num(frame["pctr"].to_numpy(), nan=0.0)
    else:
        pctr = np.zeros(len(frame))
    return nd_model, official_ndcg10(labels, sc.assign(score=pctr))


def per_day_ndcg(va_df: pd.DataFrame, scores_arr: np.ndarray):
    """NDCG@10 по каждому дню валидации отдельно."""
    out = []
    if "day" not in va_df.columns:
        return out
    for d in sorted(va_df["day"].dropna().unique()):
        m = (va_df["day"] == d).to_numpy()
        if m.sum() == 0:
            continue
        nd_m, nd_p = evaluate(va_df.loc[m], scores_arr[m])
        out.append((float(d), nd_m, nd_p))
    return out


def zscore_within_search(pred: np.ndarray, sids: np.ndarray) -> np.ndarray:
    s = pd.Series(np.asarray(pred, dtype="float64"))
    g = s.groupby(sids)
    z = (s - g.transform("mean")) / g.transform("std")
    return z.fillna(0.0).to_numpy()  


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=".", help="папка с train.csv.gz, test.csv.gz, sample_submission.csv")
    p.add_argument("--train", default=None)
    p.add_argument("--test", default=None)
    p.add_argument("--sample", default=None)
    p.add_argument("--out", default="submission.csv")
    p.add_argument("--valid-days", type=int, default=2)
    p.add_argument("--no-text", action="store_true", help="без текстовых TF-IDF признаков")
    p.add_argument("--no-te", action="store_true", help="отключить target encoding")
    p.add_argument("--te-alpha", type=float, default=20.0, help="сила сглаживания TE (попробуйте 20/50/100)")
    p.add_argument("--no-day", action="store_true", help="не использовать фичу day")
    p.add_argument("--objective", choices=["lambdarank", "rank_xendcg"], default="lambdarank")
    p.add_argument("--seeds", type=int, default=1, help="ансамбль сидов для финального прогноза")
    p.add_argument("--max-rounds", type=int, default=2500)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--num-leaves", type=int, default=127)
    p.add_argument("--min-data-in-leaf", type=int, default=100)
    p.add_argument("--no-refit", action="store_true", help="не переобучать на всех днях после валидации")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    t0 = time.time()

    data_dir = Path(args.data_dir)
    train_path = Path(args.train) if args.train else data_dir / "train.csv.gz"
    test_path = Path(args.test) if args.test else data_dir / "test.csv.gz"
    sample_path = Path(args.sample) if args.sample else data_dir / "sample_submission.csv"
    for path in (train_path, test_path, sample_path):
        if not path.exists():
            raise SystemExit(f"Не найден файл: {path}. Запустите скрипт из папки с данными "
                             f"или укажите --train/--test/--sample.")

    log(f"читаю {train_path}")
    train_df = load_csv(train_path)
    if "target" not in train_df.columns:
        raise SystemExit("В train нет колонки target")
    log(f"train: {len(train_df):,} строк, {train_df['search_id'].nunique():,} выдач; "
        f"target>0: {(train_df['target'].fillna(0) > 0).mean():.4f}, "
        f"контакт (target>=3): {(train_df['target'].fillna(0) >= 3).mean():.4f}")
    log(f"читаю {test_path}")
    test_df = load_csv(test_path, columns=RAW_COLS)
    sample_df = load_csv(sample_path, columns=ID_COLS)
    log(f"test: {len(test_df):,} строк, {test_df['search_id'].nunique():,} выдач; "
        f"sample: {len(sample_df):,} пар")

    fp = test_fingerprint(test_df[["search_id", "item_id"]])
    if fp == EXPECTED_TEST_FINGERPRINT:
        log("fingerprint теста совпадает с packed_sample_submission.csv — ок")
    else:
        log(f"ВНИМАНИЕ: fingerprint теста {fp} не совпадает с ожидаемым "
            f"{EXPECTED_TEST_FINGERPRINT} — возможно, другая версия test.csv.gz")

    te_tr = te_te = None
    if args.no_te:
        log("target encoding отключён (--no-te)")
    else:
        log(f"target encoding (alpha={args.te_alpha:g}; ключи: {', '.join(TE_KEYS)})")
        te_tr, te_te = add_target_encoding(train_df, test_df, args.te_alpha, args.seed)
        cov = test_df["item_id"].isin(set(train_df["item_id"])).mean()
        vc = train_df["item_id"].value_counts()
        log(f"  покрытие test item_id из train: {cov:.1%}; в train {len(vc):,} уникальных item, "
            f"медиана {vc.median():g} показов, ≥3 показов у {(vc >= 3).mean():.0%} — "
            f"чем выше, тем сильнее TE")

    log("строю маппинг категорий и текстовый корпус (train+test)")
    mapping = fit_category_mapping(train_df, test_df)
    text = None
    if args.no_text:
        log("текстовые признаки отключены (--no-text)")
    else:
        try:
            text = TextArtifact().fit(train_df, test_df)
            log("текстовые признаки включены (TF-IDF query-title)")
        except ImportError:
            log("scikit-learn не найден — продолжаю без текстовых признаков "
                "(pip install scikit-learn, чтобы включить)")
    catday_med = fit_catday_price_median(train_df, test_df)

    log("строю признаки train")
    X = build_feature_matrix(train_df, mapping, text, catday_med)
    if te_tr is not None:
        X = pd.concat([X, te_tr], axis=1)
    if args.no_day and "day" in X.columns:
        X = X.drop(columns=["day"])
    y = train_df["target"].fillna(0).clip(0, 3).astype("int32")
    feature_cols = list(X.columns)
    log(f"признаков: {len(feature_cols)}")

    tr_idx, va_idx, split_info = pick_split(train_df, args.valid_days, args.seed)
    tr_df, X_tr, y_tr, g_tr = group_sorted(
        train_df.iloc[tr_idx].reset_index(drop=True),
        X.iloc[tr_idx].reset_index(drop=True),
        y.iloc[tr_idx].reset_index(drop=True))
    va_df, X_va, y_va, g_va = group_sorted(
        train_df.iloc[va_idx].reset_index(drop=True),
        X.iloc[va_idx].reset_index(drop=True),
        y.iloc[va_idx].reset_index(drop=True))
    log(f"split: train {len(tr_df):,} строк / {len(g_tr):,} выдач, "
        f"valid {len(va_df):,} строк / {len(g_va):,} выдач ({split_info})")

    params = {
        "objective": args.objective,
        "metric": "ndcg",
        "eval_at": [10],
        "lambdarank_truncation_level": 10,
        "label_gain": [0, 1, 2, 3],   
        "learning_rate": args.lr,
        "num_leaves": args.num_leaves,
        "min_data_in_leaf": args.min_data_in_leaf,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "max_bin": 255,
        "seed": args.seed,
        "verbosity": -1,
    }
    log(f"учу модель ({args.objective}, early stopping на NDCG@10 valid)")
    lgb_tr = lgb.Dataset(X_tr, label=y_tr.to_numpy(), group=g_tr,
                         categorical_feature=CATEG_COLS, free_raw_data=True)
    lgb_va = lgb.Dataset(X_va, label=y_va.to_numpy(), group=g_va,
                         categorical_feature=CATEG_COLS, reference=lgb_tr)
    model = lgb.train(params, lgb_tr, num_boost_round=args.max_rounds,
                      valid_sets=[lgb_va], valid_names=["valid"],
                      callbacks=[lgb.early_stopping(200, verbose=False),
                                 lgb.log_evaluation(period=200)])
    best_iter = max(model.best_iteration, 1)

    va_pred = model.predict(X_va, num_iteration=best_iter)
    nd_model, nd_pctr = evaluate(va_df, va_pred)
    log(f"NDCG@10 valid: модель {nd_model:.6f} | бейзлайн pctr {nd_pctr:.6f} | "
        f"итераций {best_iter} | {time.time() - t0:.0f} c")
    for d, nd_m, nd_p in per_day_ndcg(va_df, va_pred):
        log(f"  день {d:g}: модель {nd_m:.6f} | pctr {nd_p:.6f}"
            + ("  <-- модель проигрывает" if nd_m < nd_p else ""))
    log("правило: конфиг лучше только если выигрывает pctr на КАЖДОМ дне валидации")

    valid_path = Path(args.out).with_name(Path(args.out).stem + "_valid.csv")
    pd.DataFrame({
        "search_id": va_df["search_id"].to_numpy(),
        "item_id": va_df["item_id"].to_numpy(),
        "day": va_df["day"].to_numpy(),
        "target": va_df["target"].to_numpy(),
        "pctr": va_df["pctr"].to_numpy() if "pctr" in va_df.columns else np.nan,
        "score": va_pred,
    }).to_csv(valid_path, index=False)
    log(f"валидационные скоры: {valid_path} (используются make_stack.py)")

    imp = model.feature_importance("gain")
    top = sorted(zip(feature_cols, imp), key=lambda kv: -kv[1])[:15]
    log("топ-15 признаков (gain): " + ", ".join(f"{n}={v:,.0f}" for n, v in top))

    log("прогноз на test")
    X_test = build_feature_matrix(test_df, mapping, text, catday_med)
    if te_te is not None:
        X_test = pd.concat([X_test, te_te], axis=1)
    if args.no_day and "day" in X_test.columns:
        X_test = X_test.drop(columns=["day"])
    X_test = X_test[feature_cols]

    if not args.no_refit:
        n_seeds = max(1, args.seeds)
        log(f"переобучаю на всех днях ({best_iter} итераций)"
            + (f" × {n_seeds} сидов" if n_seeds > 1 else ""))
        _, X_all, y_all, g_all = group_sorted(train_df, X, y)
        # free_raw_data=False: датасет используется для обучения несколькими сидами подряд
        lgb_all = lgb.Dataset(X_all, label=y_all.to_numpy(), group=g_all,
                              categorical_feature=CATEG_COLS, free_raw_data=False)
        test_sid = test_df["search_id"].to_numpy()
        preds = []
        for i, s in enumerate(range(args.seed, args.seed + n_seeds)):
            ps = dict(params)
            ps["seed"] = s
            booster = lgb.train(ps, lgb_all, num_boost_round=best_iter,
                                callbacks=[lgb.log_evaluation(period=0)])
            preds.append(booster.predict(X_test))
            log(f"  сид {s}: прогноз готов ({i + 1}/{n_seeds})")
        if len(preds) == 1:
            scores = preds[0]
        else:
            scores = np.mean([zscore_within_search(pr, test_sid) for pr in preds], axis=0)
            log("скор = среднее z-score внутри каждой выдачи по сидам")
    else:
        log("--no-refit: прогноз валидационной моделью (ансамбль сидов не применяется)")
        scores = model.predict(X_test, num_iteration=best_iter)

    if len(sample_df) != len(test_df):
        raise SystemExit(f"Число строк sample ({len(sample_df)}) != числу строк test ({len(test_df)})")
    if sample_df.duplicated(ID_COLS).any() or test_df.duplicated(ID_COLS).any():
        raise SystemExit("Повторяющиеся пары search_id,item_id")
    merged = sample_df[["search_id", "item_id"]].merge(
        test_df[["search_id", "item_id"]].assign(score=scores),
        on=["search_id", "item_id"], how="left", validate="one_to_one")
    if merged["score"].isna().any():
        raise SystemExit("Наборы пар в sample_submission и test различаются")
    if not np.isfinite(merged["score"].to_numpy()).all():
        raise SystemExit("Обнаружены нечисловые/бесконечные score")

    out_path = Path(args.out)
    merged.to_csv(out_path, index=False)
    log(f"сохранено {out_path} ({len(merged):,} строк; колонки: {list(merged.columns)})")

    pack = next((c for c in (Path.cwd() / "pack_submission.py", data_dir / "pack_submission.py",
                             Path(__file__).resolve().parent / "pack_submission.py") if c.exists()), None)
    if pack:
        pack_out = out_path.with_name("submission-top10.txt")
        pack_out.unlink(missing_ok=True)  # pack_submission.py пишет файл с флагом "x"
        log(f"упаковка: python {pack} {out_path} --candidates {test_path} --output {pack_out}")
        subprocess.run([sys.executable, str(pack), str(out_path), "--candidates", str(test_path),
                        "--output", str(pack_out)], check=True)
    else:
        log("Остался последний шаг - упаковка ответа командой (pack_submission.py из условия):\n"
            f"  python pack_submission.py {out_path} --candidates {test_path} "
            f"--output submission-top10.txt")
    log(f"готово за {time.time() - t0:.0f} c")


if __name__ == "__main__":
    main()
