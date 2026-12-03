FALLBACK_GGT_CORE = [
    ("0700.HK", "騰訊控股"), ("9988.HK", "阿里巴巴-W"), ("3690.HK", "美團-W"), ("1810.HK", "小米集團-W"),
    ("9618.HK", "京東集團-SW"), ("9888.HK", "百度集團-SW"), ("9999.HK", "網易-S"), ("1024.HK", "快手-W"),
    ("0939.HK", "建設銀行"), ("1398.HK", "工商銀行"), ("3988.HK", "中國銀行"), ("1288.HK", "農業銀行"),
    ("3968.HK", "招商銀行"), ("2318.HK", "中國平安"), ("2628.HK", "中國人壽"), ("1299.HK", "友邦保險"),
    ("0388.HK", "香港交易所"), ("0005.HK", "匯豐控股"), ("2899.HK", "紫金礦業"), ("1818.HK", "招金礦業"),
    ("1787.HK", "山東黃金"), ("3993.HK", "洛陽鉬業"), ("1378.HK", "中國宏橋"), ("0981.HK", "中芯國際"),
    ("1347.HK", "華虹半導體"), ("0020.HK", "商湯-W"), ("9880.HK", "優必選"), ("2382.HK", "舜宇光學科技"),
    ("0285.HK", "比亞迪電子"), ("1211.HK", "比亞迪股份"), ("2015.HK", "理想汽車-W"), ("9868.HK", "小鵬汽車-W"),
    ("0175.HK", "吉利汽車"), ("9863.HK", "零跑汽車"), ("0941.HK", "中國移動"), ("0728.HK", "中國電信"),
    ("0762.HK", "中國聯通"), ("0883.HK", "中國海洋石油"), ("0857.HK", "中國石油股份"), ("0386.HK", "中國石油化工股份"),
    ("1088.HK", "中國神華"), ("1177.HK", "中國生物製藥"), ("2269.HK", "藥明生物"), ("1801.HK", "信達生物"),
    ("6160.HK", "百濟神州"), ("1093.HK", "石藥集團"), ("9992.HK", "泡泡瑪特"), ("2020.HK", "安踏體育"),
    ("2331.HK", "李寧"), ("9633.HK", "農夫山泉"), ("0291.HK", "華潤啤酒"), ("1929.HK", "周大福"),
    ("0027.HK", "銀河娛樂"), ("1928.HK", "金沙中國有限公司"), ("0669.HK", "創科實業"), ("0016.HK", "新鴻基地產"),
    ("1113.HK", "長實集團"), ("0001.HK", "長和"), ("0002.HK", "中電控股"), ("0003.HK", "香港中華煤氣"),
]

def fetch_ggt_universe() -> list[dict]:
    """取得港股通成分股名單；依序嘗試：本地快取 -> AKShare -> 內置核心名單。"""
    # 1. 若已有全量快取，優先檢查 AKShare，失敗時直接用快取
    try:
        df = ak.stock_hk_ggt_components_em()
        code_col = "代码" if "代码" in df.columns else df.columns[1]
        name_col = "名称" if "名称" in df.columns else df.columns[2]

        universe = []
        seen = set()
        for _, row in df.iterrows():
            yf_code = to_yf_ticker(row[code_col])
            if yf_code in seen:
                continue
            seen.add(yf_code)
            universe.append({
                "code": yf_code,
                "raw_code": str(row[code_col]).zfill(5),
                "name": str(row[name_col]).strip(),
            })

        if len(universe) >= 300:
            CACHE_PATH.write_text(
                json.dumps(universe, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"成功從 AKShare 取得 {len(universe)} 隻港股通標的並更新快取。")
            return universe
    except Exception as exc:
        print(f"AKShare 港股通名單抓取失敗 ({exc})，改用本地快取...")

    if CACHE_PATH.exists():
        cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        print(f"已從快取載入 {len(cached)} 隻港股通標的。")
        return cached

    print(f"本地無快取檔案，啟用內置 {len(FALLBACK_GGT_CORE)} 隻核心港股通標的。")
    return [
        {"code": c, "raw_code": c.replace(".HK", "").zfill(5), "name": n}
        for c, n in FALLBACK_GGT_CORE
    ]
