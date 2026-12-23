"""週〜月の見方（7条件）を、株価学習AIのデータで検証する。

backtest_hold.py（今の人気銘柄147個）と同じ条件・同じしきい値。変えていない。
ここで使うデータの違い（株価学習AIのもの）
  - 2009年から。銘柄は「その日の売買代金が全上場の上位500」で日ごとに入れ替わる
  - 判定する日は5営業日ごと（毎週）。買いは翌営業日の始値、売りは H 営業日後の始値
  - 比べる相手は TOPIX（1305.T）。往復コスト0.2%を引く（株価学習AIと同じ）
株価学習AIの読み込み関数（features.load_wide）と、正解の作り方を、そのまま使う。
最終テストの記録（out/final_test*/openings.json）には触れない。

使い方: python backtest_hold_ai.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AI = Path(r"C:\Users\z1170\Downloads\claude作成\株価学習AI")
sys.path.insert(0, str(AI))
import config as C            # noqa: E402
import features as F          # noqa: E402

ROOT = Path(__file__).resolve().parent
HORIZONS = (5, 20, 60)
COST = 2 * C.COST_PER_SIDE     # 往復 0.2%
T_BAR = 2.6
SPLIT = pd.Timestamp(C.TEST_START)   # 2023-01-01


def main() -> int:
    w, cal = F.load_wide()
    stocks = [s for s in w["close"].columns if s != C.BENCH]
    c, o, v = (w[k][stocks] for k in ["close", "open", "volume"])
    b_o, b_c = w["open"][C.BENCH], w["close"][C.BENCH]

    # ---- 手がかり（features.stock_features と同じ式。順位に直す前の値） ----
    lr = np.log(c).diff()
    r20, r60 = c / c.shift(20) - 1, c / c.shift(60) - 1
    mom = c.shift(20) / c.shift(250) - 1
    vol60 = lr.rolling(60, min_periods=45).std() * np.sqrt(250)
    hi52 = c / c.rolling(250, min_periods=200).max() - 1
    m25 = c.rolling(25, min_periods=20).mean()
    m75 = c.rolling(75, min_periods=60).mean()
    up_trend, dn_trend = (c > m25) & (m25 > m75), (c < m25) & (m25 < m75)
    turn20 = (c * v).rolling(20, min_periods=15).mean()
    elig = (c.notna().cumsum() >= C.MIN_HISTORY) & c.notna() & (v > 0) & (turn20 >= C.MIN_TURNOVER) \
        & (w["turn_rank"][stocks] <= C.TOP_N)
    rk = lambda x: x.where(elig).rank(axis=1, pct=True) * 100      # その日の対象銘柄の中での百分位

    pos = F.sample_positions(cal)
    dates = cal[pos]
    conds = {
        "上昇トレンド（終値＞25日線＞75日線）": up_trend,
        "下降トレンド（終値＜25日線＜75日線）": dn_trend,
        "中期の強さ上位20%（60日騰落）": rk(r60) >= 80,
        "12-1か月モメンタム上位20%": rk(mom) >= 80,
        "52週高値の5%以内": hi52 >= -0.05,
        "1か月の売られすぎ（20日騰落 下位20%）": rk(r20) <= 20,
        "低ボラ（60日の変動 下位20%）": rk(vol60) <= 20,
    }

    px_in = o.shift(-1).fillna(c.shift(-1))
    bin_ = b_o.shift(-1).fillna(b_c.shift(-1))
    out = {"cost": COST * 100, "t_bar": T_BAR, "step": C.STEP, "horizons": list(HORIZONS),
           "universe": f"その日の売買代金が全上場の上位{C.TOP_N}（日ごとに入れ替わる）", "results": []}
    first, last = None, None
    for H in HORIZONS:
        px_out = o.shift(-(H + 1)).fillna(c.shift(-(H + 1)))
        b_out = b_o.shift(-(H + 1)).fillna(b_c.shift(-(H + 1)))
        fwd = (px_out / px_in - 1).loc[dates]
        bfwd = (b_out / bin_ - 1).loc[dates]
        el = elig.loc[dates] & fwd.notna() & bfwd.notna().to_numpy()[:, None]
        ex = (fwd.sub(bfwd, axis=0)).where(el)                               # TOPIX との差（コスト前）
        xs = fwd.where(el)
        xs = xs.sub(xs.mean(axis=1), axis=0)                                  # 同じ日の対象銘柄の平均との差
        net = ex - COST
        valid_dates = el.any(axis=1)
        first, last = str(dates[valid_dates][0].date()), str(dates[valid_dates][-1].date())

        def stat(mask: pd.DataFrame, sel: pd.Series) -> dict:
            m = mask.loc[sel.index[sel]] & el.loc[sel.index[sel]]
            n = int(m.to_numpy().sum())
            if n == 0:
                return {"n": 0}
            e, x, nt = ex.loc[m.index].where(m), xs.loc[m.index].where(m), net.loc[m.index].where(m)
            day_e, day_x = e.mean(axis=1).dropna(), x.mean(axis=1).dropna()
            eff = max(len(day_e) * C.STEP / H, 1.0)                           # 保有期間の重なりを考えた標本数
            tt = lambda d: float(d.mean() / (d.std(ddof=1) / np.sqrt(eff))) if len(d) > 5 and d.std() > 0 else None
            hit = float((nt.to_numpy()[m.to_numpy()] > 0).mean())
            return {"n": n, "dates": int(len(day_e)), "per_date": round(n / len(day_e), 1),
                    "excess": round(float(np.nanmean(e.to_numpy()[m.to_numpy()])) * 100, 2),
                    "net": round(float(np.nanmean(nt.to_numpy()[m.to_numpy()])) * 100, 2),
                    "hit": round(hit * 100, 1),
                    "t": None if tt(day_e) is None else round(tt(day_e), 2),
                    "xs": round(float(np.nanmean(x.to_numpy()[m.to_numpy()])) * 100, 2),
                    "t_xs": None if tt(day_x) is None else round(tt(day_x), 2)}

        all_mask = el
        sel_all = pd.Series(True, index=dates)
        base = stat(all_mask, sel_all)
        out[f"all{H}"] = base
        print(f"\n== 保有{H}営業日  対象{base['n']:,}件  TOPIXにコスト後で勝つ割合（くじ引き）{base['hit']}%  期間 {first}〜{last}")
        for name, mask in conds.items():
            mk = mask.loc[dates].fillna(False) & el
            s = stat(mk, sel_all)
            s["edge"] = round(s["hit"] - base["hit"], 1) if s["n"] else None
            s.update(name=name, H=H)
            early_sel, late_sel = pd.Series(dates < SPLIT, index=dates), pd.Series(dates >= SPLIT, index=dates)
            s["early"], s["late"] = stat(mk, early_sel), stat(mk, late_sel)
            s["early"]["edge"] = round(s["early"]["hit"] - stat(all_mask, early_sel)["hit"], 1) if s["early"]["n"] else None
            s["late"]["edge"] = round(s["late"]["hit"] - stat(all_mask, late_sel)["hit"], 1) if s["late"]["n"] else None
            s["by_year"] = {str(y): stat(mk, pd.Series(dates.year == y, index=dates)) for y in sorted(set(dates.year))}
            out["results"].append(s)
            star = "★" if (s.get("t") or 0) > T_BAR else ("▼" if (s.get("t") or 0) < -T_BAR else " ")
            print(f"{star}{name:<34} n={s['n']:>7,} 勝つ割合{s['hit']}%(差{s['edge']:+}) TOPIX超過{s['excess']:+}% コスト後{s['net']:+}% t={s['t']} | 前半(〜2022) 差{s['early'].get('edge')} 後半(2023〜) 差{s['late'].get('edge')} t_後半={s['late'].get('t')}")
    out["period"] = [first, last]
    (ROOT / "backtest_hold_ai.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
