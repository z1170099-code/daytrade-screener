"""スクリーナーの各条件を、過去の日足で検証する。

問い: 「ある日の引け後に条件に当てはまった銘柄を、翌営業日の始値で入って終値で出したらどうなったか」
  - 買い（始値で買い→終値で売り）と売り（始値で売り→終値で買い戻し）の両方を見る
  - 同じ日の全銘柄の平均（売買代金10億円以上）を引いた「超過」も出す（相場全体の上げ下げを除くため）
  - 往復コストを引いた後の勝率・平均も出す

しきい値は template.html の PRESETS と同じ。検証のために変えてはいない（変えると当てはめになる）。

使い方: python backtest.py            （取得して検証、backtest結果.md と backtest.json を作る）
        python backtest.py --cache    （前回取得した日足を使う）
        python backtest.py --cost 0.2 （往復コストを％で指定。既定 0.1）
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

from universe import UNIVERSE

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "cache_hist.pkl"
START = "2019-01-01"
SPLIT_JUMP = 0.40   # 1日で±40%超は分割の修正漏れとみなし、その日とその翌日を使わない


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
        if len(d) >= 200:
            out[t] = d
    return out


def features(d: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, v = (d[k] for k in ["Open", "High", "Low", "Close", "Volume"])
    pc = c.shift(1)
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f = pd.DataFrame(index=d.index)
    f["chg"] = c / pc - 1
    f["gap"] = o / pc - 1
    f["volx"] = v / v.shift(1).rolling(20).mean()
    f["tov"] = (c * v).rolling(20).mean() / 1e8
    f["intra"] = ((h - l) / o).rolling(20).mean() * 100
    f["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    f["dev25"] = (c / c.rolling(25).mean() - 1) * 100
    f["brk"] = c > h.shift(1).rolling(20).max()
    f["brkdn"] = c < l.shift(1).rolling(20).min()
    # 翌営業日の始値→終値
    f["ret"] = c.shift(-1) / o.shift(-1) - 1
    f["nrange"] = ((h - l) / o).shift(-1)      # 翌営業日の値幅（高値−安値）÷始値
    # 分割の修正漏れの日を除く（その日の前後）
    bad = (c / pc - 1).abs() > SPLIT_JUMP
    bad = bad | bad.shift(-1, fill_value=False) | bad.shift(1, fill_value=False) | bad.shift(-2, fill_value=False)
    f["bad"] = bad
    return f


def build_panel(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    parts = []
    for t, d in raw.items():
        f = features(d)
        f["code"] = t[:-2]
        parts.append(f)
    p = pd.concat(parts).rename_axis("date").reset_index()
    p = p.dropna(subset=["volx", "tov", "intra", "rsi", "dev25", "ret", "nrange"])
    n0 = len(p)
    p = p[~p["bad"]]
    print(f"銘柄日の数 {len(p):,}（分割の修正漏れで除いた {n0 - len(p):,}）")
    p = p[p["tov"] >= 10]   # アプリの既定と同じ。売買代金10億円未満は除く
    # 動きやすさスコア（その日の一覧の中での順位の平均）
    g = p.groupby("date")
    rk = lambda col: g[col].rank(pct=True) * 100
    p["score"] = 0.4 * rk("tov") + 0.35 * rk("intra") + 0.25 * rk("volx")
    p["rank_score"] = p.groupby("date")["score"].rank(ascending=False, method="first")
    p["base"] = p.groupby("date")["ret"].transform("mean")    # その日の全銘柄平均
    p["base_range"] = p.groupby("date")["nrange"].transform("mean")
    return p


CONDITIONS = [
    ("動きやすさ上位10銘柄", lambda p: p["rank_score"] <= 10),
    ("出来高急増（2倍以上）", lambda p: p["volx"] >= 2),
    ("20日高値を更新（出来高1.2倍以上）", lambda p: p["brk"] & (p["volx"] >= 1.2)),
    ("20日安値を割った（出来高1.2倍以上）", lambda p: p["brkdn"] & (p["volx"] >= 1.2)),
    ("売られすぎ（RSI35以下／25日乖離-7%以下）", lambda p: (p["rsi"] <= 35) | (p["dev25"] <= -7)),
    ("買われすぎ（RSI70以上／25日乖離+7%以上）", lambda p: (p["rsi"] >= 70) | (p["dev25"] >= 7)),
    ("寄りのギャップ上（+2%以上）", lambda p: p["gap"] >= 0.02),
    ("寄りのギャップ下（-2%以下）", lambda p: p["gap"] <= -0.02),
    ("値幅が広い・売買が多い（50億円以上・3%以上）", lambda p: (p["tov"] >= 50) & (p["intra"] >= 3)),
]


def stats(e: pd.DataFrame, cost: float) -> dict:
    """e: 条件に当てはまった銘柄日。ret は翌日の始値→終値。"""
    n = len(e)
    if n == 0:
        return {"n": 0}
    r = e["ret"]
    ex = r - e["base"]
    day = ex.groupby(e["date"]).mean()            # 同じ日の銘柄は同じ相場で動くので、日ごとに平均してから検定する
    t = day.mean() / (day.std(ddof=1) / np.sqrt(len(day))) if len(day) > 2 and day.std() > 0 else np.nan
    return {
        "n": int(n),
        "days": int(day.size),
        "per_day": round(n / e["date"].nunique(), 1),
        "mean": round(float(r.mean()) * 100, 3),
        "median": round(float(r.median()) * 100, 3),
        "excess": round(float(ex.mean()) * 100, 3),
        "t_excess": round(float(t), 2) if t == t else None,
        "win_long": round(float((r - cost > 0).mean()) * 100, 1),
        "win_short": round(float((-r - cost > 0).mean()) * 100, 1),
        "win_long0": round(float((r > 0).mean()) * 100, 1),       # コスト0（寄成→引成で値ずれが小さい場合の上限）
        "win_short0": round(float((-r > 0).mean()) * 100, 1),
        "net_long": round(float((r - cost).mean()) * 100, 3),
        "net_short": round(float((-r - cost).mean()) * 100, 3),
        "range": round(float(e["nrange"].mean()) * 100, 2),
        "range_base": round(float(e["base_range"].mean()) * 100, 2),
        "range_ratio": round(float(e["nrange"].mean() / e["base_range"].mean()), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--cost", type=float, default=0.1, help="往復コスト（％）。スプレッドとすべりを含めた目安")
    a = ap.parse_args()
    cost = a.cost / 100

    if a.cache and RAW.exists():
        raw = pickle.loads(RAW.read_bytes())
    else:
        raw = fetch()
        RAW.write_bytes(pickle.dumps(raw))
    p = build_panel(raw)
    first, last = p["date"].min().date(), p["date"].max().date()
    allr = stats(p, cost)
    print(f"全体の翌日値幅 平均 {allr['range']}%")
    print(f"期間 {first}〜{last}  {p['code'].nunique()}銘柄  全体（売買代金10億円以上）: 買い平均 {allr['mean']}%  勝率 {allr['win_long']}%")

    split = pd.Timestamp("2023-01-01")
    out = {"cost": a.cost, "period": [str(first), str(last)], "all": allr, "conditions": []}
    for name, fn in CONDITIONS:
        e = p[fn(p)]
        s = stats(e, cost)
        s["name"] = name
        if s["n"]:
            s["by_year"] = {str(y): stats(g, cost) for y, g in e.groupby(e["date"].dt.year)}
            s["early"] = stats(e[e["date"] < split], cost)
            s["late"] = stats(e[e["date"] >= split], cost)
        out["conditions"].append(s)
        print(f"{name:<36} n={s['n']:>6} 買い勝率{s.get('win_long')} 売り勝率{s.get('win_short')} 超過{s.get('excess')}% t={s.get('t_excess')} 翌日値幅{s.get('range')}%（同日平均の{s.get('range_ratio')}倍）")

    (ROOT / "backtest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_md(out)
    return 0


def write_md(o: dict) -> None:
    c = o["cost"]
    L = [f"# 条件ごとの過去の成績（{o['period'][0]}〜{o['period'][1]}）", "",
         "引け後に条件へ当てはまった銘柄を、**翌営業日の始値で入り、同じ日の終値で出した**場合です。",
         f"往復コストは {c}% を引いています。売買代金10億円以上の銘柄だけが対象です。", "",
         f"全体（条件なし）: 平均 {o['all']['mean']}%、買いの勝率 {o['all']['win_long']}%、売りの勝率 {o['all']['win_short']}%", "",
         "| 条件 | 件数 | 1日あたり | 買い勝率 | 売り勝率 | 買い平均(コスト後) | 売り平均(コスト後) | 超過(買い) | t値 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in o["conditions"]:
        if not s["n"]:
            continue
        L.append(f"| {s['name']} | {s['n']:,} | {s['per_day']} | {s['win_long']}% | {s['win_short']}% | "
                 f"{s['net_long']}% | {s['net_short']}% | {s['excess']}% | {s['t_excess']} |")
    L += ["", "## 翌日の値幅（高値−安値）÷始値", "",
          "同じ日の全銘柄の平均に対する倍率です。1より大きければ、翌日に動く幅が広かった条件です。",
          "往復コスト（" + str(c) + "%）より値幅が十分広くないと、値幅を取れても手元に残りません。", "",
          "| 条件 | 翌日の値幅 | 同じ日の平均 | 倍率 |", "|---|---:|---:|---:|"]
    for s in o["conditions"]:
        if s["n"]:
            L.append(f"| {s['name']} | {s['range']}% | {s['range_base']}% | {s['range_ratio']}倍 |")
    L += ["", "## 前半（〜2022年）と後半（2023年〜）", "",
          "| 条件 | 前半の件数 | 前半 買い勝率 | 前半 超過 | 後半の件数 | 後半 買い勝率 | 後半 超過 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for s in o["conditions"]:
        if s["n"] and s["early"].get("n") and s["late"].get("n"):
            e, l = s["early"], s["late"]
            L.append(f"| {s['name']} | {e['n']:,} | {e['win_long']}% | {e['excess']}% | {l['n']:,} | {l['win_long']}% | {l['excess']}% |")
    (ROOT / "backtest結果.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
