import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yfinance as yf
import pandas as pd
import numpy as np
import mplfinance as mpf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_JSONL = os.path.join(BASE_DIR, "datasets", "borsa_vision_dataset_v2.jsonl")
CHART_DIR = os.path.join(BASE_DIR, "grafikler_v2")
os.makedirs(CHART_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUTPUT_JSONL), exist_ok=True)

# Expanded stock list (US Tech/Semiconductors + BIST Industrials/Banking/Aviation)
TICKERS = [
    ("NVDA", "NVIDIA"),
    ("AAPL", "Apple"),
    ("PLTR", "Palantir"),
    ("MSFT", "Microsoft"),
    ("TSLA", "Tesla"),
    ("AMD", "AMD"),
    ("AVGO", "Broadcom"),
    ("THYAO.IS", "Türk Hava Yolları"),
    ("ASELS.IS", "Aselsan"),
    ("TUPRS.IS", "Tüpraş"),
    ("KCHOL.IS", "Koç Holding"),
    ("SASA.IS", "Sasa Polyester"),
    ("EREGL.IS", "Erdemir"),
    ("YKBNK.IS", "Yapı Kredi Bankası")
]

# 13 Timeframes and actual window length (bars) for each
TIMEFRAMES = [
    ("1m", "1 Dakikalık", "1d", "1m", 75),
    ("5m", "5 Dakikalık", "5d", "5m", 75),
    ("15m", "15 Dakikalık", "5d", "15m", 75),
    ("1h", "1 Saatlik", "1mo", "1h", 75),
    ("4h", "4 Saatlik", "3mo", "1h", 80),
    ("1d", "Günlük (1D)", "6mo", "1d", 80),
    ("1wk", "Haftalık (1W)", "2y", "1wk", 80),
    ("1mo", "Aylık (1M)", "5y", "1mo", 60),
    ("3mo", "3 Aylık", "6mo", "1d", 65),
    ("1y", "1 Yıllık", "1y", "1d", 252),
    ("3y", "3 Yıllık (36 Ay)", "3y", "1mo", 36),
    ("5y", "5 Yıllık (60 Ay)", "5y", "1mo", 60),
    ("10y", "10 Yıllık (120 Ay)", "10y", "1mo", 120),
]

# TradingView standard color palette
tv_marketcolors = mpf.make_marketcolors(
    up="#26a69a",
    down="#ef5350",
    edge="inherit",
    wick="inherit",
    volume={"up": "#26a69a80", "down": "#ef535080"}
)
tv_style = mpf.make_mpf_style(
    base_mpf_style="yahoo",
    marketcolors=tv_marketcolors,
    gridstyle=":",
    gridcolor="#e0e0e0",
    facecolor="#ffffff",
    figcolor="#ffffff"
)

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50)

def resample_4h(df):
    return df.resample("4h").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum"
    }).dropna()

print("1/3: TradingView stili + RSI panelli 13 zaman dilimi mum grafikleri üretiliyor...\n")

new_records = []
chart_count = 0

for ticker, name in TICKERS:
    print(f"-> {ticker} ({name}) çekiliyor...")
    currency = "TL" if ticker.endswith(".IS") else "USD"
    verified_daily = False

    for code, label, period, interval, bar_limit in TIMEFRAMES:
        try:
            df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
            if df is None or df.empty:
                continue

            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()

            if code == "4h":
                df = resample_4h(df)

            if len(df) < 15:
                continue

            df_plot = df.tail(bar_limit).copy()
            df_plot["RSI"] = calculate_rsi(df_plot["Close"], 14)

            last_close = float(df_plot["Close"].iloc[-1])
            prev_close = float(df_plot["Close"].iloc[-2])
            change_pct = ((last_close - prev_close) / prev_close) * 100
            last_rsi = float(df_plot["RSI"].iloc[-1])
            period_high = float(df_plot["High"].max())
            period_low = float(df_plot["Low"].min())
            last_date = str(df_plot.index[-1])[:16]

            if code == "1d" and not verified_daily:
                print(f"   [DOĞRULAMA] {ticker} | Tarih: {last_date} | Son Kapanış: {last_close:.2f} {currency} | RSI(14): {last_rsi:.1f}")
                verified_daily = True

            # Lower panel RSI(14) and 30/70 reference lines
            add_plots = [
                mpf.make_addplot(df_plot["RSI"], panel=2, color="#7e57c2", width=1.3, ylabel="RSI(14)", ylim=(0, 100)),
                mpf.make_addplot([70]*len(df_plot), panel=2, color="#ef5350", linestyle="--", width=0.8),
                mpf.make_addplot([30]*len(df_plot), panel=2, color="#26a69a", linestyle="--", width=0.8),
            ]

            mav_tuple = (20, 50) if len(df_plot) >= 50 else (10, 20)

            safe_ticker = ticker.replace(".", "_")
            img_path = os.path.join(CHART_DIR, f"{safe_ticker}_{code}.png")

            mpf.plot(
                df_plot,
                type="candle",
                style=tv_style,
                mav=mav_tuple,
                volume=True,
                addplot=add_plots,
                panel_ratios=(6, 2, 2),
                title=f"\n{ticker} ({name}) - {label} | Son: {last_close:.2f} {currency}",
                savefig=dict(fname=img_path, dpi=115, bbox_inches="tight")
            )
            chart_count += 1

            # Generate expert technical analysis output
            trend_yorum = "yükseliş eğiliminde (boğa kontrolü)" if change_pct >= 0 else "satış baskısı altında (ayı kontrolü)"
            rsi_yorum = (
                "aşırı alım bölgesinde (70 üzeri, kâr realizasyonu riski)" if last_rsi >= 70
                else "aşırı satım bölgesinde (30 altı, tepki yükselişi potansiyeli)" if last_rsi <= 30
                else "nötr/dengeli momentum bölgesinde"
            )

            output_text = (
                f"**{name} ({ticker}) - {label} Teknik Grafik Analizi**\n\n"
                f"1. **Fiyat ve Trend Görünümü:** Grafikte son mum kapanışı **{last_close:.2f} {currency}** seviyesinde gerçekleşmiş olup "
                f"bir önceki bara göre **%{change_pct:+.2f}** değişimle {trend_yorum} seyretmektedir. "
                f"İncelenen {len(df_plot)} barlık pencerede tepe direnci **{period_high:.2f} {currency}**, dip desteği ise **{period_low:.2f} {currency}** seviyesindedir.\n"
                f"2. **Hareketli Ortalamalar ve RSI(14):** Grafik üzerindeki SMA{mav_tuple[0]} ve SMA{mav_tuple[1]} eğrileri dinamik destek/direnç bölgelerini oluştururken, "
                f"alt paneldeki RSI(14) göstergesi **{last_rsi:.1f}** değeriyle {rsi_yorum} hareket etmektedir.\n"
                f"3. **2 Aylık Senaryo (YTD - Yatırım Tavsiyesi Değildir):** Mevcut kanal yapısı korunduğu sürece yukarı yönlü hareketlerde "
                f"**{period_high:.2f} {currency}** direnci hedeflenebilir; olası geri çekilmelerde **{period_low:.2f} {currency}** ana destek olarak izlenmelidir. *Bu analiz eğitim amaçlıdır, yatırım tavsiyesi değildir (YTD).*"
            )

            new_records.append({
                "instruction": "Sen TradingView mum grafiklerini, SMA hareketli ortalamalarını ve alt paneldeki RSI(14) göstergesini profesyonelce okuyan uzman bir borsa analistisin.",
                "input": f"Ekteki {name} ({ticker}) {label} mum grafiğini teknik göstergeler, destek-direnç seviyeleri ve 2 aylık senaryo açısından analiz et.",
                "output": output_text,
                "image": f"grafikler_v2/{safe_ticker}_{code}.png"
            })

        except Exception as e:
            print(f"   [Uyarı] {ticker} {code} atlandı: {e}")

print(f"\n2/3: Toplam {chart_count} adet TradingView + RSI panelli YENİ grafik '{CHART_DIR}' klasörüne çizildi.")

# Include old text data (rows without images in borsa_vision_dataset.jsonl)
text_records = []
OLD_VISION_JSONL = os.path.join(BASE_DIR, "datasets", "borsa_vision_dataset.jsonl")
if os.path.exists(OLD_VISION_JSONL):
    with open(OLD_VISION_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                if not item.get("image"):
                    text_records.append(item)

all_records = text_records + new_records
with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
    for rec in all_records:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

print(f"3/3: {len(text_records)} metin + {len(new_records)} yeni grafik = Toplam {len(all_records)} satırlık '{OUTPUT_JSONL}' hazır!")
