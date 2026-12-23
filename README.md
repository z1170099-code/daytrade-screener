# デイトレ候補スクリーナー

日本株147銘柄を、前日までの確定した日足から条件で絞る1枚のページ。
平日の朝 7:30（日本時間）に GitHub Actions が株価を取り直して公開する。

- 売買の助言ではない。上がるか下がるかは予想しない（過去検証では方向はほぼ当たらなかった。backtest結果.md）
- 手元で作り直す: `python build.py`（または 更新.bat）
- 銘柄を足す: universe.py に1行
- 条件ごとの過去検証: `python backtest.py`（結果は backtest.json と backtest結果.md。build.py がページに埋め込む）
