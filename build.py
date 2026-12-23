"""日足を取得して、デイトレ向けの指標を計算し、index.html に埋め込む。

使い方:  python build.py            （取得して index.html を作り直す）
         python build.py --cache    （前回取得した株価を使う。見た目の確認用）

取得するのは確定した日足だけ。取引時間中に動かしたときは、その日の途中の足を捨てる。
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from universe import UNIVERSE

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "cache_raw.pkl"
JST = timezone(timedelta(hours=9))
SPARK_DAYS = 30


def fetch() -> dict[str, pd.DataFrame]:
    tickers = [f"{c}.T" for c, _, _ in UNIVERSE]
    df = yf.download(
        tickers, period="2y", interval="1d", group_by="ticker",
        auto_adjust=False, threads=True, progress=False,
    )
    out = {}
    for t in tickers:
        try:
            d = df[t][["Open", "High", "Low", "Close", "Volume"]].dropna()
        except KeyError:
            continue
        if len(d) >= 80:
            out[t] = d
    return out


def drop_unfinished(d: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """今日の足が、場が終わる前のものなら捨てる（15:30 以降は確定とみなす）。"""
    if len(d) and d.index[-1].date() == now.date() and (now.hour, now.minute) < (15, 30):
        return d.iloc[:-1]
    return d


def rsi(close: pd.Series, n: int = 14) -> float:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up.iloc[-1] / dn.iloc[-1] if dn.iloc[-1] else np.inf
    return float(100 - 100 / (1 + rs))


def metrics(d: pd.DataFrame) -> dict:
    o, h, l, c, v = (d[k] for k in ["Open", "High", "Low", "Close", "Volume"])
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().iloc[-1]
    C, Cp = c.iloc[-1], c.iloc[-2]
    H, L, O = h.iloc[-1], l.iloc[-1], o.iloc[-1]
    vol20 = v.iloc[-21:-1].mean()
    turnover20 = (c * v).iloc[-20:].mean()
    hi20 = h.iloc[-21:-1].max()
    lo20 = l.iloc[-21:-1].min()
    ma5, ma25 = c.iloc[-5:].mean(), c.iloc[-25:].mean()
    ma75 = c.iloc[-75:].mean()
    intraday = ((h - l) / o).iloc[-20:].mean()
    P = (H + L + C) / 3
    spark = c.iloc[-SPARK_DAYS:]
    n = len(c)
    ma75v = float(c.iloc[-75:].mean())
    hi252 = float(h.iloc[-252:].max())
    mom = float(c.iloc[-21] / c.iloc[-251] - 1) * 100 if n >= 251 else None   # 12か月前〜1か月前（直近1か月は除く）
    return {
        "date": d.index[-1].strftime("%Y-%m-%d"),
        "close": round(float(C), 1),
        "chg": round(float(C / Cp - 1) * 100, 2),
        "gap": round(float(O / Cp - 1) * 100, 2),
        "range": round(float((H - L) / Cp) * 100, 2),
        "closepos": round(float((C - L) / (H - L)), 2) if H > L else 0.5,
        "volx": round(float(v.iloc[-1] / vol20), 2) if vol20 else 0,
        "tov": round(float(turnover20) / 1e8, 1),
        "atr": round(float(atr / C) * 100, 2),
        "intra": round(float(intraday) * 100, 2),
        "rsi": round(rsi(c), 1),
        "dev5": round(float(C / ma5 - 1) * 100, 2),
        "dev25": round(float(C / ma25 - 1) * 100, 2),
        "trend": 1 if ma25 > ma75 else -1,
        "r5": round(float(C / c.iloc[-6] - 1) * 100, 2),
        "r20": round(float(C / c.iloc[-21] - 1) * 100, 2),
        "r60": round(float(C / c.iloc[-61] - 1) * 100, 2),
        "mom": round(mom, 2) if mom is not None else None,
        "near": round((float(C) / hi252 - 1) * 100, 2),
        "vol60": round(float(c.pct_change().iloc[-60:].std() * np.sqrt(252)) * 100, 1),
        "dev75": round(float(C / ma75v - 1) * 100, 2),
        "up_trend": bool(C > ma25 > ma75v),
        "dn_trend": bool(C < ma25 < ma75v),
        "brk": bool(C > hi20),
        "brkdn": bool(C < lo20),
        "tohi": round(float(C / hi20 - 1) * 100, 2),
        "H": round(float(H), 1), "L": round(float(L), 1), "Cp": round(float(Cp), 1),
        "S1": round(float(2 * P - H), 1), "R1": round(float(2 * P - L), 1), "P": round(float(P), 1),
        "spark": [round(float(x), 1) for x in spark],
    }


def pct_rank(values: list[float]) -> list[int]:
    s = pd.Series(values)
    return [int(x) for x in (s.rank(pct=True) * 100).round()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", action="store_true")
    args = ap.parse_args()

    now = datetime.now(JST)
    if args.cache and RAW.exists():
        raw = pickle.loads(RAW.read_bytes())
    else:
        raw = fetch()
        RAW.write_bytes(pickle.dumps(raw))

    rows = []
    for code, name, sector in UNIVERSE:
        d = raw.get(f"{code}.T")
        if d is None:
            continue
        d = drop_unfinished(d, now)
        if len(d) < 80:
            continue
        m = metrics(d)
        m.update(code=code, name=name, sector=sector)
        rows.append(m)

    if not rows:
        print("株価を1件も取得できませんでした。ネットワークを確認してください。")
        return 1

    # 動きやすさスコア = 売買代金・値幅・出来高の、一覧の中での順位（0〜100）の平均。方向は予想しない。
    liq = pct_rank([r["tov"] for r in rows])
    vol = pct_rank([r["intra"] for r in rows])
    act = pct_rank([r["volx"] for r in rows])
    for r, a, b, c in zip(rows, liq, vol, act):
        r["score"] = round(0.4 * a + 0.35 * b + 0.25 * c)

    # 週〜月向けの順位（売買代金10億円以上の銘柄の中での百分位。backtest_hold.py と同じ決め方）
    liquid = [r for r in rows if r["tov"] >= 10]
    for key, name in [("r20", "r20p"), ("r60", "r60p"), ("mom", "momp"), ("vol60", "volp")]:
        s = pd.Series({r["code"]: r[key] for r in liquid if r.get(key) is not None})
        rk = (s.rank(pct=True) * 100).round(1)
        for r in rows:
            r[name] = float(rk[r["code"]]) if r["code"] in rk.index else None

    latest = max(r["date"] for r in rows)
    rows = [r for r in rows if r["date"] == latest]   # 売買停止などで古い日付の銘柄は外す
    payload = {
        "generated": now.strftime("%Y-%m-%d %H:%M"),
        "asof": latest,
        "n": len(rows),
        "rows": rows,
        "bt": json.loads((ROOT / "backtest.json").read_text(encoding="utf-8")) if (ROOT / "backtest.json").exists() else None,
        "hold": json.loads((ROOT / "backtest_hold.json").read_text(encoding="utf-8")) if (ROOT / "backtest_hold.json").exists() else None,
        "hold_ai": json.loads((ROOT / "backtest_hold_ai.json").read_text(encoding="utf-8")) if (ROOT / "backtest_hold_ai.json").exists() else None,
    }
    html = (ROOT / "template.html").read_text(encoding="utf-8")
    html = html.replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    (ROOT / "index.html").write_text(html, encoding="utf-8")
    missing = len(UNIVERSE) - len(rows)
    print(f"{len(rows)} 銘柄（取得できなかった・日付が古い: {missing}）  基準日 {latest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
