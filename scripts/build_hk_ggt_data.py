import json
import os
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import yfinance as yf

HKT = ZoneInfo("Asia/Hong_Kong")
DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = DATA_DIR / "hk_ggt_data.json"

CORE_GGT_STOCKS = [
    ("0700.HK", "騰訊控股", "科技互聯網"), ("9988.HK", "阿里巴巴-W", "科技互聯網"),
    ("3690.HK", "美團-W", "科技互聯網"), ("1810.HK", "小米集團-W", "科技互聯網"),
    ("9618.HK", "京東集團-SW", "科技互聯網"), ("9888.HK", "百度集團-SW", "科技互聯網"),
    ("9999.HK", "網易-S", "科技互聯網"), ("1024.HK", "快手-W", "科技互聯網"),
    ("0939.HK", "建設銀行", "內銀金融"), ("1398.HK", "工商銀行", "內銀金融"),
    ("3988.HK", "中國銀行", "內銀金融"), ("1288.HK", "農業銀行", "內銀金融"),
    ("3968.HK", "招商銀行", "內銀金融"), ("2318.HK", "中國平安", "內銀金融"),
    ("2628.HK", "中國人壽", "內銀金融"), ("1299.HK", "友邦保險", "內銀金融"),
    ("0388.HK", "香港交易所", "內銀金融"), ("0005.HK", "匯豐控股", "內銀金融"),
    ("2899.HK", "紫金礦業", "黃金有色"), ("1818.HK", "招金礦業", "黃金有色"),
    ("1787.HK", "山東黃金", "黃金有色"), ("3993.HK", "洛陽鉬業", "黃金有色"),
    ("1378.HK", "中國宏橋", "黃金有色"), ("0981.HK", "中芯國際", "半導體AI"),
    ("1347.HK", "華虹半導體", "半導體AI"), ("0020.HK", "商湯-W", "半導體AI"),
    ("9880.HK", "優必選", "半導體AI"), ("2382.HK", "舜宇光學科技", "半導體AI"),
    ("0285.HK", "比亞迪電子", "半導體AI"), ("1211.HK", "比亞迪股份", "新能源車"),
    ("2015.HK", "理想汽車-W", "新能源車"), ("9868.HK", "小鵬汽車-W", "新能源車"),
    ("0175.HK", "吉利汽車", "新能源車"), ("9863.HK", "零跑汽車", "新能源車"),
    ("0941.HK", "中國移動", "高息電訊能源"), ("0728.HK", "中國電信", "高息電訊能源"),
    ("0762.HK", "中國聯通", "高息電訊能源"), ("0883.HK", "中國海洋石油", "高息電訊能源"),
    ("0857.HK", "中國石油股份", "高息電訊能源"), ("0386.HK", "中國石油化工股份", "高息電訊能源"),
    ("1088.HK", "中國神華", "高息電訊能源"), ("1177.HK", "中國生物製藥", "醫藥生物"),
    ("2269.HK", "藥明生物", "醫藥生物"), ("1801.HK", "信達生物", "醫藥生物"),
    ("6160.HK", "百濟神州", "醫藥生物"), ("1093.HK", "石藥集團", "醫藥生物"),
    ("9992.HK", "泡泡瑪特", "消費內需"), ("2020.HK", "安踏體育", "消費內需"),
    ("2331.HK", "李寧", "消費內需"), ("9633.HK", "農夫山泉", "消費內需"),
    ("0291.HK", "華潤啤酒", "消費內需"), ("1929.HK", "周大福", "消費內需"),
    ("0027.HK", "銀河娛樂", "消費內需"), ("1928.HK", "金沙中國有限公司", "消費內需"),
    ("0669.HK", "創科實業", "港股通綜合"), ("0016.HK", "新鴻基地產", "港股通綜合"),
    ("1113.HK", "長實集團", "港股通綜合"), ("0001.HK", "長和", "港股通綜合"),
    ("0002.HK", "中電控股", "港股通綜合"), ("0003.HK", "香港中華煤氣", "港股通綜合"),
    ("6693.HK", "赤峰黃金", "黃金有色"),
]


def is_hk_trading_day() -> bool:
    if os.getenv("FORCE_RUN", "false").lower() == "true":
        return True
    try:
        cal = xcals.get_calendar("XHKG")
        today_hkt = pd.Timestamp(datetime.now(HKT).date())
        return bool(cal.is_session(today_hkt))
    except Exception:
        return True


def download_batches(tickers: list[str], batch_size: int = 30) -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        try:
            raw = yf.download(
                tickers=batch,
                period="15mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=False,
                progress=False,
            )
            if raw is None or raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                top = set(raw.columns.get_level_values(0))
                for t in batch:
                    if t in top:
                        df = raw[t].dropna(subset=["Close"])
                        if len(df) >= 30:
                            result[t] = df
            elif len(batch) == 1:
                df = raw.dropna(subset=["Close"])
                if len(df) >= 30:
                    result[batch[0]] = df
        except Exception as exc:
            print(f"批次 {i // batch_size + 1} 下載略過: {exc}")
        time.sleep(1.5)
    return result


def main():
    if not is_hk_trading_day():
        print("今日非港股交易日，跳過更新。")
        return

    code_meta = {c: (n, s) for c, n, s in CORE_GGT_STOCKS}
    tickers = sorted(set([c for c, _, _ in CORE_GGT_STOCKS] + ["^HSI", "3033.HK"]))
    data_map = download_batches(tickers, batch_size=30)

    if "^HSI" not in data_map:
        raise RuntimeError("無法取得恒生指數 (^HSI) 行情數據。")

    valid_codes = [c for c, _, _ in CORE_GGT_STOCKS if c in data_map]
    close_df = pd.concat({c: data_map[c]["Close"] for c in valid_codes}, axis=1).sort_index()
    pct_df = close_df.pct_change()
    sma40_df = close_df.rolling(40).mean()

    up_4 = (pct_df >= 0.04).sum(axis=1)
    down_4 = (pct_df <= -0.04).sum(axis=1)
    ratio_5d = up_4.rolling(5).sum() / down_4.rolling(5).sum().replace(0, 1)
    ratio_10d = up_4.rolling(10).sum() / down_4.rolling(10).sum().replace(0, 1)
    valid_cnt = close_df.notna().sum(axis=1).replace(0, 1)
    t2108 = ((close_df > sma40_df).sum(axis=1) / valid_cnt) * 100

    breadth_history = [
        {
            "date": d.strftime("%Y-%m-%d"),
            "up_4pct": int(up_4.loc[d]),
            "down_4pct": int(down_4.loc[d]),
            "ratio_5d": round(float(ratio_5d.loc[d]), 2),
            "ratio_10d": round(float(ratio_10d.loc[d]), 2),
            "t2108": round(float(t2108.loc[d]), 1),
        }
        for d in reversed(close_df.index[-15:])
    ]

    rs_raw = 0.4 * close_df.pct_change(min(63, len(close_df) - 1)).iloc[-1].fillna(0) + 0.6 * close_df.pct_change(min(126, len(close_df) - 1)).iloc[-1].fillna(0)
    rs_pct = (rs_raw.rank(pct=True) * 98 + 1).round().astype(int)

    stocks_out = []
    for code in valid_codes:
        df = data_map[code]
        close = df["Close"]
        vol = df["Volume"] if "Volume" in df.columns else pd.Series(0.0, index=close.index)

        last_c = float(close.iloc[-1])
        prev_c = float(close.iloc[-2]) if len(close) >= 2 else last_c
        chg_1d = ((last_c / prev_c) - 1) * 100 if prev_c > 0 else 0.0

        sma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else float(close.mean())
        sma150 = float(close.rolling(150).mean().iloc[-1]) if len(close) >= 150 else np.nan
        sma200_s = close.rolling(200).mean()
        sma200 = float(sma200_s.iloc[-1]) if len(close) >= 200 else np.nan
        sma200_prev = float(sma200_s.iloc[-21]) if len(close) >= 221 else np.nan

        high_52w = float(close.tail(252).max())
        low_52w = float(close.tail(252).min())
        dist_high = ((last_c / high_52w) - 1) * 100 if high_52w > 0 else 0.0
        dist_low = ((last_c / low_52w) - 1) * 100 if low_52w > 0 else 0.0

        avg_v20 = float(vol.tail(20).mean())
        last_v = float(vol.iloc[-1])
        rvol = last_v / avg_v20 if avg_v20 > 0 else 1.0
        rs_val = int(rs_pct.get(code, 50))

        checks = {
            "price_above_150_200": bool(not np.isnan(sma200) and last_c > sma150 and last_c > sma200),
            "sma150_above_200": bool(not np.isnan(sma200) and sma150 > sma200),
            "sma200_uptrend": bool(not np.isnan(sma200_prev) and sma200 > sma200_prev),
            "sma50_above_150_200": bool(not np.isnan(sma200) and sma50 > sma150 and sma50 > sma200),
            "price_above_50": bool(last_c > sma50),
            "above_52w_low_30pct": bool(dist_low >= 30.0),
            "within_52w_high_25pct": bool(dist_high >= -25.0),
            "rs_above_70": bool(rs_val >= 70),
        }
        m_score = sum(checks.values())
        m_pass = m_score == 8
        high_20d = float(close.tail(21).iloc[:-1].max()) if len(close) >= 21 else last_c
        vol_bo = bool(chg_1d >= 3.5 and rvol >= 1.5 and last_c >= high_20d * 0.98)

        name, sector = code_meta[code]
        stocks_out.append({
            "code": code,
            "name": name,
            "sector": sector,
            "price": round(last_c, 2),
            "chg_1d": round(chg_1d, 2),
            "rs_rating": rs_val,
            "rvol": round(rvol, 2),
            "turnover_m_hkd": round((last_c * last_v) / 1e6, 1),
            "sma50": round(sma50, 2),
            "sma150": round(sma150, 2) if not np.isnan(sma150) else None,
            "sma200": round(sma200, 2) if not np.isnan(sma200) else None,
            "dist_high_pct": round(dist_high, 1),
            "dist_low_pct": round(dist_low, 1),
            "stage": "Stage 2" if (not np.isnan(sma150) and last_c > sma150 and sma50 > sma150) else "Stage 1/3/4",
            "minervini_score": m_score,
            "minervini_pass": m_pass,
            "minervini_checks": checks,
            "vol_breakout": vol_bo,
            "history_60d": [round(float(x), 2) for x in close.tail(60).tolist()],
        })

    stocks_out.sort(key=lambda x: (x["minervini_pass"], x["rs_rating"], x["turnover_m_hkd"]), reverse=True)

    hsi = data_map["^HSI"]["Close"]
    hsi_last = float(hsi.iloc[-1])
    hsi_sma50 = float(hsi.rolling(50).mean().iloc[-1]) if len(hsi) >= 50 else hsi_last
    hsi_sma200 = float(hsi.rolling(200).mean().iloc[-1]) if len(hsi) >= 200 else hsi_last
    latest_b = breadth_history[0]

    exposure = (
        (25 if hsi_last > hsi_sma50 else 0)
        + (25 if hsi_last > hsi_sma200 else 0)
        + int(min(25, max(0, latest_b["t2108"] * 0.4)))
        + int(min(25, max(0, latest_b["ratio_5d"] * 12)))
    )

    hstech = data_map["3033.HK"]["Close"] if "3033.HK" in data_map else hsi
    idx_30 = pd.concat([hsi.rename("hsi"), hstech.rename("hstech")], axis=1).dropna().tail(30)

    payload = {
        "meta": {
            "updated_at_hkt": datetime.now(HKT).strftime("%Y-%m-%d %H:%M HKT"),
            "trade_date": close_df.index[-1].strftime("%Y-%m-%d"),
            "universe": "HK Southbound Stock Connect (港股通)",
            "universe_count": len(stocks_out),
            "minervini_count": sum(1 for s in stocks_out if s["minervini_pass"]),
            "breakout_count": sum(1 for s in stocks_out if s["vol_breakout"]),
        },
        "market_exposure": {
            "score": exposure,
            "regime": "積極進攻" if exposure >= 70 else "審慎選股" if exposure >= 45 else "防禦減倉",
            "hsi_close": round(hsi_last, 2),
            "hsi_above_sma50": bool(hsi_last > hsi_sma50),
            "hsi_above_sma200": bool(hsi_last > hsi_sma200),
        },
        "indices_30d": [
            {"date": d.strftime("%Y-%m-%d"), "hsi": round(float(r["hsi"]), 2), "hstech_etf": round(float(r["hstech"]), 3)}
            for d, r in idx_30.iterrows()
        ],
        "southbound_flow_30d": [],
        "breadth_15d": breadth_history,
        "rrg": [],
        "stocks": stocks_out,
    }

    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"更新完成！共 {len(stocks_out)} 隻港股通標的已寫入 {OUTPUT_PATH}。")


if __name__ == "__main__":
    main()
