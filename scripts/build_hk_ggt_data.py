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
CACHE_PATH = DATA_DIR / "ggt_universe_cache.json"
OUTPUT_PATH = DATA_DIR / "hk_ggt_data.json"

SECTOR_PROXIES = {
    "科技互聯網": ["0700.HK", "9988.HK", "3690.HK", "1810.HK", "9618.HK", "9888.HK", "9999.HK", "1024.HK"],
    "內銀金融": ["0939.HK", "1398.HK", "3988.HK", "1288.HK", "3968.HK", "2318.HK", "1299.HK", "0388.HK", "0005.HK"],
    "黃金有色": ["2899.HK", "1818.HK", "1787.HK", "3993.HK", "1378.HK", "6693.HK"],
    "半導體AI": ["0981.HK", "1347.HK", "0020.HK", "9880.HK", "2382.HK", "0285.HK"],
    "新能源車": ["1211.HK", "2015.HK", "9868.HK", "0175.HK", "9863.HK"],
    "高息電訊能源": ["0941.HK", "0728.HK", "0762.HK", "0883.HK", "0857.HK", "0386.HK", "1088.HK"],
    "醫藥生物": ["1177.HK", "2269.HK", "1801.HK", "6160.HK", "1093.HK"],
    "消費內需": ["9992.HK", "2020.HK", "2331.HK", "9633.HK", "0291.HK", "1929.HK", "0027.HK", "1928.HK"],
}

FALLBACK_GGT_CORE = [
    ("0700.HK", "騰訊控股"), ("9988.HK", "阿里巴巴-W"), ("3690.HK", "美團-W"), ("1810.HK", "小米集團-W"),
    ("6693.HK", "赤峰黃金"), ("2899.HK", "紫金礦業"), ("0981.HK", "中芯國際"), ("1211.HK", "比亞迪股份"),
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

def load_ggt_universe() -> list[dict]:
    if CACHE_PATH.exists():
        try:
            cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(cached, list) and len(cached) > 0:
                print(f"成功讀取本地港股通快取：共 {len(cached)} 隻標的。")
                return cached
        except Exception as exc:
            print(f"讀取本地快取異常 ({exc})，改用備援名單。")
    return [{"code": c, "raw_code": c.replace(".HK", "").zfill(5), "name": n} for c, n in FALLBACK_GGT_CORE]

def download_ohlcv_batches(tickers: list[str], batch_size: int = 50) -> dict[str, pd.DataFrame]:
    data_map: dict[str, pd.DataFrame] = {}
    total_batches = (len(tickers) - 1) // batch_size + 1 if tickers else 0

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        b_idx = i // batch_size + 1
        print(f"下載行情批次 {b_idx}/{total_batches} ({len(batch)} 隻)...")
        try:
            raw = yf.download(
                tickers=batch,
                period="15mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
            if raw is None or raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                top_levels = set(raw.columns.get_level_values(0))
                for t in batch:
                    if t in top_levels:
                        sub = raw[t].dropna(subset=["Close"])
                        if len(sub) >= 10:
                            data_map[t] = sub
            elif len(batch) == 1:
                sub = raw.dropna(subset=["Close"])
                if len(sub) >= 10:
                    data_map[batch[0]] = sub
        except Exception as exc:
            print(f"批次 {b_idx} 下載略過: {exc}")
        time.sleep(0.5)

    return data_map

def compute_rrg(data_map: dict[str, pd.DataFrame], bench_close: pd.Series) -> list[dict]:
    bench_w = bench_close.resample("W-FRI").last().dropna()
    rrg_list = []

    for sector, members in SECTOR_PROXIES.items():
        series_list = [data_map[m]["Close"].pct_change() for m in members if m in data_map]
        if not series_list:
            continue
        ew_ret = pd.concat(series_list, axis=1).mean(axis=1).fillna(0)
        sec_w = ((1 + ew_ret).cumprod() * 100).resample("W-FRI").last().dropna()
        aligned = pd.concat([sec_w.rename("sec"), bench_w.rename("bench")], axis=1).dropna()
        if len(aligned) < 20:
            continue

        rs_raw = 100 * (aligned["sec"] / aligned["bench"])
        rs_mean = rs_raw.rolling(10).mean()
        rs_std = rs_raw.rolling(10).std().replace(0, np.nan)
        rs_ratio = (100 + ((rs_raw - rs_mean) / rs_std) * 2.5).dropna()

        roc = rs_ratio.pct_change(1) * 100
        roc_mean = roc.rolling(10).mean()
        roc_std = roc.rolling(10).std().replace(0, np.nan)
        rs_mom = (100 + ((roc - roc_mean) / roc_std) * 2.5).dropna()

        tail_idx = rs_ratio.index.intersection(rs_mom.index)[-8:]
        if len(tail_idx) < 4:
            continue

        trail = [
            {
                "date": d.strftime("%Y-%m-%d"),
                "rs_ratio": round(float(rs_ratio.loc[d]), 2),
                "rs_momentum": round(float(rs_mom.loc[d]), 2),
            }
            for d in tail_idx
        ]
        latest = trail[-1]
        quad = (
            "Leading" if latest["rs_ratio"] >= 100 and latest["rs_momentum"] >= 100
            else "Weakening" if latest["rs_ratio"] >= 100
            else "Improving" if latest["rs_momentum"] >= 100
            else "Lagging"
        )
        rrg_list.append({
            "sector": sector,
            "quadrant": quad,
            "rs_ratio": latest["rs_ratio"],
            "rs_momentum": latest["rs_momentum"],
            "trail": trail,
        })
    return rrg_list

def main():
    if not is_hk_trading_day():
        print("今日非港股交易日，跳過更新。")
        return

    universe = load_ggt_universe()
    code_to_name = {u["code"]: u["name"] for u in universe}

    ticker_to_sector = {}
    for sec, members in SECTOR_PROXIES.items():
        for m in members:
            ticker_to_sector[m] = sec

    proxy_tickers = [t for lst in SECTOR_PROXIES.values() for t in lst]
    all_tickers = sorted(set([u["code"] for u in universe] + ["^HSI", "3033.HK"] + proxy_tickers))
    data_map = download_ohlcv_batches(all_tickers, batch_size=50)

    if "^HSI" not in data_map:
        raise RuntimeError("無法取得恒生指數 (^HSI) 行情數據。")

    ggt_codes = [u["code"] for u in universe if u["code"] in data_map]
    close_df = pd.concat({c: data_map[c]["Close"] for c in ggt_codes}, axis=1).sort_index()
    pct_df = close_df.pct_change()
    sma40_df = close_df.rolling(40, min_periods=10).mean()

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

    def ret_at(df: pd.DataFrame, lookback: int) -> pd.Series:
        step = min(lookback, max(1, len(df) - 1))
        return (df.iloc[-1] / df.iloc[-1 - step] - 1).fillna(0.0)

    rs_raw = 0.40 * ret_at(close_df, 63) + 0.30 * ret_at(close_df, 126) + 0.30 * ret_at(close_df, 252)
    rs_percentile = (rs_raw.rank(pct=True) * 98 + 1).round().astype(int)

    stocks_out = []
    for code in ggt_codes:
        df = data_map[code]
        close = df["Close"]
        vol = df["Volume"] if "Volume" in df.columns else pd.Series(0.0, index=close.index)

        last_close = float(close.iloc[-1])
        prev_close = float(close.iloc[-2]) if len(close) >= 2 else last_close
        chg_1d = ((last_close / prev_close) - 1) * 100 if prev_close > 0 else 0.0

        sma50 = float(close.rolling(min(50, len(close))).mean().iloc[-1])
        sma150 = float(close.rolling(150).mean().iloc[-1]) if len(close) >= 150 else np.nan
        sma200_s = close.rolling(200).mean()
        sma200 = float(sma200_s.iloc[-1]) if len(close) >= 200 else np.nan
        sma200_20d = float(sma200_s.iloc[-21]) if len(close) >= 221 else np.nan

        win_52w = close.tail(min(252, len(close)))
        high_52w = float(win_52w.max())
        low_52w = float(win_52w.min())
        dist_high_pct = ((last_close / high_52w) - 1) * 100 if high_52w > 0 else 0.0
        dist_low_pct = ((last_close / low_52w) - 1) * 100 if low_52w > 0 else 0.0

        avg_vol_20 = float(vol.tail(min(20, len(vol))).mean())
        last_vol = float(vol.iloc[-1])
        rvol = last_vol / avg_vol_20 if avg_vol_20 > 0 else 1.0
        turnover_m = (last_close * last_vol) / 1e6
        rs_rating = int(rs_percentile.get(code, 50))

        m_checks = {
            "price_above_150_200": bool(not np.isnan(sma200) and last_close > sma150 and last_close > sma200),
            "sma150_above_200": bool(not np.isnan(sma200) and sma150 > sma200),
            "sma200_uptrend": bool(not np.isnan(sma200_20d) and sma200 > sma200_20d),
            "sma50_above_150_200": bool(not np.isnan(sma200) and sma50 > sma150 and sma50 > sma200),
            "price_above_50": bool(last_close > sma50),
            "above_52w_low_30pct": bool(dist_low_pct >= 30.0),
            "within_52w_high_25pct": bool(dist_high_pct >= -25.0),
            "rs_above_70": bool(rs_rating >= 70),
        }
        minervini_score = sum(m_checks.values())
        minervini_pass = minervini_score == 8
        high_20d = float(close.tail(min(21, len(close))).iloc[:-1].max()) if len(close) >= 2 else last_close
        vol_breakout = bool(chg_1d >= 3.5 and rvol >= 1.5 and last_close >= high_20d * 0.98)

        stage = (
            "Stage 2" if (not np.isnan(sma150) and last_close > sma150 and sma50 > sma150)
            else "Stage 4" if (not np.isnan(sma150) and last_close < sma150 and sma50 < sma150)
            else "Stage 1/3"
        )

        stocks_out.append({
            "code": code,
            "name": code_to_name.get(code, code),
            "sector": ticker_to_sector.get(code, "港股通綜合"),
            "price": round(last_close, 2),
            "chg_1d": round(chg_1d, 2),
            "rs_rating": rs_rating,
            "rvol": round(rvol, 2),
            "turnover_m_hkd": round(turnover_m, 1),
            "sma50": round(sma50, 2),
            "sma150": round(sma150, 2) if not np.isnan(sma150) else None,
            "sma200": round(sma200, 2) if not np.isnan(sma200) else None,
            "dist_high_pct": round(dist_high_pct, 1),
            "dist_low_pct": round(dist_low_pct, 1),
            "stage": stage,
            "minervini_score": minervini_score,
            "minervini_pass": minervini_pass,
            "minervini_checks": m_checks,
            "vol_breakout": vol_breakout,
            "history_60d": [round(float(x), 2) for x in close.tail(min(60, len(close))).tolist()],
        })

    stocks_out.sort(key=lambda x: (x["minervini_pass"], x["rs_rating"], x["turnover_m_hkd"]), reverse=True)

    hsi = data_map["^HSI"]["Close"]
    hsi_last = float(hsi.iloc[-1])
    hsi_sma50 = float(hsi.rolling(min(50, len(hsi))).mean().iloc[-1])
    hsi_sma200 = float(hsi.rolling(min(200, len(hsi))).mean().iloc[-1])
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
        "rrg": compute_rrg(data_map, hsi),
        "stocks": stocks_out,
    }

    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"更新完成！共 {len(stocks_out)} 隻港股通標的已寫入 data/hk_ggt_data.json。")

if __name__ == "__main__":
    main()
