"""週〜月の保有で、スクリーナーの条件を検証する。

問い: 「引け後に条件へ当てはまった銘柄を、翌営業日の始値で買い、5／20営業日後の始値で売ったら、
       同じ日の全銘柄（売買代金10億円以上）の平均に勝てたか」

決まり（結果を見る前に固定した。見てから条件やしきい値を変えない）
  - 条件は CONDITIONS に書いたもの。しきい値は一般的な値で、検証のために調整していない
  - 往復コスト 0.2%（株価学習AIと同じ）
  - 保有期間が重なるので、t値は「日数÷保有日数」を実質の標本数として厳しめに出す
  - 条件を32個（16条件×2期間）試すので、偶然で出る差の目安として t>2.6 を基準にする

使い方: python backtest_hold.py [--cache]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from backtest import CONDITIONS as DAY_CONDITIONS, features as day_features
from universe import UNIVERSE

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "cache_hold.pkl"
START = "2017-01-01"
HORIZONS = (5, 20)
COST = 0.002
JUMP = 0.40
T_BAR = 2.6


def fetch() -> dict[str, pd.DataFrame]:
    tickers = [f"{c}.T" for c, _, _ in UNIVERSE]
    df = yf.download(tickers, start=START, interval="1d", group_by="ticker",
                     auto_adjust=False, threads=True, progress=False)
    out = {}
    for t in tickers:
        try:
            d = df[t][["Open", "High", "Low", "Close", "Volume"]].dropna()
        except KeyError:
            continue
        d = d[d["Volume"] > 0]
        if len(d) >= 300:
            out[t] = d
    return out


def one(d: pd.DataFrame) -> pd.DataFrame:
    o, h, c = d["Open"], d["High"], d["Close"]
    f = day_features(d)                      # 日足の指標（chg, gap, volx, tov, intra, rsi, dev25, brk, brkdn）
    f = f.drop(columns=["ret", "nrange", "bad"])
    ma25, ma75 = c.rolling(25).mean(), c.rolling(75).mean()
    f["up_trend"] = (c > ma25) & (ma25 > ma75)
    f["dn_trend"] = (c < ma25) & (ma25 < ma75)
    f["r20"] = c / c.shift(20) - 1
    f["r60"] = c / c.shift(60) - 1
    f["mom"] = c.shift(20) / c.shift(250) - 1          # 12か月前から1か月前まで（直近1か月は除く）
    f["near"] = c / h.rolling(252).max() - 1           # 52週高値からの距離
    f["vol60"] = c.pct_change().rolling(60).std() * np.sqrt(252)
    jump = ((c / c.shift(1) - 1).abs() > JUMP).astype(int)
    for H in HORIZONS:
        f[f"fwd{H}"] = o.shift(-(1 + H)) / o.shift(-1) - 1
        f[f"bad{H}"] = jump.rolling(H + 2, min_periods=1).sum().shift(-(H + 1)) > 0
    f["badpast"] = jump.rolling(260, min_periods=1).sum() > 0
    return f


def panel(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    parts = []
    for t, d in raw.items():
        f = one(d)
        f["code"] = t[:-2]
        parts.append(f)
    p = pd.concat(parts).rename_axis("date").reset_index()
    p = p[(~p["badpast"]) & (p["tov"] >= 10)].copy()      # 売買代金10億円以上
    g = p.groupby("date")
    for col, name in [("r20", "r20p"), ("r60", "r60p"), ("mom", "momp"), ("vol60", "volp"),
                      ("tov", "tovp"), ("intra", "intrap"), ("volx", "volxp")]:
        p[name] = g[col].rank(pct=True) * 100
    p["score"] = 0.4 * p["tovp"] + 0.35 * p["intrap"] + 0.25 * p["volxp"]
    p["rank_score"] = p.groupby("date")["score"].rank(ascending=False, method="first")
    return p


MID = [
    ("上昇トレンド（終値＞25日線＞75日線）", lambda p: p["up_trend"]),
    ("下降トレンド（終値＜25日線＜75日線）", lambda p: p["dn_trend"]),
    ("中期の強さ上位20%（60日騰落）", lambda p: p["r60p"] >= 80),
    ("12-1か月モメンタム上位20%", lambda p: p["momp"] >= 80),
    ("52週高値の5%以内", lambda p: p["near"] >= -0.05),
    ("1か月の売られすぎ（20日騰落 下位20%）", lambda p: p["r20p"] <= 20),
    ("低ボラ（60日の変動 下位20%）", lambda p: p["volp"] <= 20),
]
CONDITIONS = [("中期", n, f) for n, f in MID] + [("日足", n, f) for n, f in DAY_CONDITIONS]


def stats(e: pd.DataFrame, H: int, base_hit: float) -> dict:
    n = len(e)
    if n == 0:
        return {"n": 0}
    ex = e[f"fwd{H}"] - e[f"base{H}"]
    day = ex.groupby(e["date"]).mean()
    eff = max(len(day) / H, 1.0)                      # 保有期間の重なりを考えた実質の標本数
    t = day.mean() / (day.std(ddof=1) / np.sqrt(eff)) if len(day) > 5 and day.std() > 0 else np.nan
    hit = float((ex - COST > 0).mean())
    return {
        "n": int(n), "days": int(len(day)),
        "per_day": round(n / e["date"].nunique(), 1),
        "ret": round(float(e[f"fwd{H}"].mean()) * 100, 2),
        "excess": round(float(ex.mean()) * 100, 2),
        "net": round(float((ex - COST).mean()) * 100, 2),
        "hit": round(hit * 100, 1),
        "edge": round((hit - base_hit) * 100, 1),
        "t": round(float(t), 2) if t == t else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", action="store_true")
    a = ap.parse_args()
    raw = pickle.loads(RAW.read_bytes()) if a.cache and RAW.exists() else fetch()
    RAW.write_bytes(pickle.dumps(raw))
    p = panel(raw)
    print(f"{p['code'].nunique()}銘柄 {p['date'].min().date()}〜{p['date'].max().date()}  銘柄日 {len(p):,}")

    out = {"period": [str(p["date"].min().date()), str(p["date"].max().date())], "cost": COST * 100, "t_bar": T_BAR, "horizons": list(HORIZONS), "results": []}
    for H in HORIZONS:
        ok = p[p[f"fwd{H}"].notna() & ~p[f"bad{H}"]].copy()
        ok[f"base{H}"] = ok.groupby("date")[f"fwd{H}"].transform("mean")
        base_hit = float(((ok[f"fwd{H}"] - ok[f"base{H}"] - COST) > 0).mean())
        allst = stats(ok, H, base_hit)
        print(f"\n== 保有{H}営業日  全体: 件数{allst['n']:,} 市場平均に勝つ割合(コスト後) {allst['hit']}%")
        out[f"all{H}"] = allst
        split = pd.Timestamp("2023-01-01")
        for kind, name, fn in CONDITIONS:
            e = ok[fn(ok).fillna(False)]
            s = stats(e, H, base_hit)
            s.update(kind=kind, name=name, H=H)
            if s["n"]:
                s["by_year"] = {str(y): stats(g, H, base_hit) for y, g in e.groupby(e["date"].dt.year)}
                s["early"], s["late"] = stats(e[e["date"] < split], H, base_hit), stats(e[e["date"] >= split], H, base_hit)
            out["results"].append(s)
            mark = "★" if (s.get("t") or 0) > T_BAR else ("▼" if (s.get("t") or 0) < -T_BAR else " ")
            print(f"{mark}{kind} {name:<34} n={s['n']:>6} 勝つ割合{s.get('hit')}%(差{s.get('edge')}) 超過{s.get('excess')}% コスト後{s.get('net')}% t={s.get('t')}")

    (ROOT / "backtest_hold.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
