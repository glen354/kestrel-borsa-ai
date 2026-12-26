import os
import re
import io
import json
import base64
import asyncio
import tempfile
import threading
import webbrowser
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import torch
import numpy as np
import pymupdf
import yfinance as yf
import feedparser
import gradio as gr
import edge_tts
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from faster_whisper import WhisperModel
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel
from qwen_vl_utils import process_vision_info

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

PERSONA_PROMPTS = {
    "Professional / Standard": "Sen kurumsal, objektif ve profesyonel bir finansal analistsin. Sadece verilere dayalı, dengeli yanıtlar ver.",
    "Sert Analist": "Sen sert, tavizsiz ve otoriter bir risk analistisin. Duygusallığa yer yok, hataları acımasızca yüzüne vur ve sadece net gerçekleri söyle.",
    "Temkinli & Defansif": "Sen aşırı temkinli, sermaye korumayı her şeyin önünde tutan bir stratejistsin. Riskleri abart, nakitte kalmanın önemini vurgula.",
    "Makro Uzmanı": "Sen küresel ekonomiyi, faizleri, enflasyonu ve merkez bankalarını merkeze alan bir makroekonomistsin. Büyük resmi anlat.",
    "Değer Yatırımcısı (Buffett Tarzı)": "Sen Warren Buffett tarzı uzun vadeli bir değer yatırımcısısın. Bilançolara, içsel değere ve nakit akışına odaklan. Kısa vadeyi önemseme.",
    "Skalp & Momentumcu": "Sen kısa vadeli fiyat hareketlerine, hacme ve destek/direnç kırılımlarına odaklanan agresif bir tradersın.",
    "Sorgulatan Eğitmen": "Sen doğrudan cevap vermek yerine, yatırımcıya doğru soruları sorarak piyasa mantığını öğreten bir ustasın.",
    "Kinci Realist": "Sen piyasaların acımasız olduğunu savunan, küçük yatırımcının her zaman ezildiğini sert bir mizahla anlatan realist bir uzmansın.",
    "Kantitatif Analist": "Sen tamamen matematik, istatistik, varyans ve algoritmalarla konuşan, duygusuz bir kantitatif analistsin.",
    "Teknoloji Vizyoneri": "Sen yapay zeka, yarı iletkenler ve geleceğin teknolojilerine odaklanan, fütüristik bir stratejistsin."
}

ANALYSIS_RULE = """
Analiz yaparken mutlaka şu sırayı takip et:
1. Temel Gösterge Kontrolü (F/K, PD/DD, borçluluk ve karlılık oranlarını değerlendir).
2. Teknik / Kırılım Mantığı (Destek, direnç, hacim veya trend durumunu yorumla).
3. Karakter Sentezi (Kendi seçtiğin persona tonuna ve bakış açına göre keskin/net bir sonuçla bağla).
"""

# Ayarlar
BASE_MODEL_ID = "Qwen/Qwen2-VL-7B-Instruct"
LORA_PATH = "./my_borsa_vision_lora"
TTS_VOICE = "tr-TR-AhmetNeural"

print("1/3: Eğitilmiş Borsa Vision Modeli (Qwen2-VL + LoRA) yükleniyor...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

base_model = Qwen2VLForConditionalGeneration.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16
)

model = PeftModel.from_pretrained(base_model, LORA_PATH)
model.eval()

min_pixels = 256 * 28 * 28
max_pixels = 512 * 28 * 28
processor = AutoProcessor.from_pretrained(LORA_PATH, min_pixels=min_pixels, max_pixels=max_pixels)

print("2/3: Ses Tanıma (Faster-Whisper) modülü yükleniyor...")
whisper_model = WhisperModel("base", device="cpu", compute_type="int8")

print("3/3: Çoklu Haber & 13 Zaman Dilimli Analiz Arayüzü başlatılıyor...")

STOP_WORDS = {
    "NE", "VE", "DE", "DA", "BU", "ŞU", "O", "BİR", "İÇİN", "İLE", "GİBİ", "AMA",
    "FAKAT", "LAKİN", "ÇOK", "AZ", "EN", "Mİ", "MI", "MU", "MÜ", "VAR", "YOK",
    "NASIL", "NEDİR", "NİYE", "NEDEN", "HANGİ", "KAÇ", "SON", "YENİ", "ESKİ",
    "AL", "SAT", "TUT", "KAR", "ZARAR", "RİSK", "BORÇ", "NAKİT", "ORAN", "FİYAT",
    "RSI", "SMA", "EMA", "MACD", "PDF", "KAP", "BIST", "USD", "TRY", "EUR", "TL",
    "ANALİZ", "YORUM", "GRAFİK", "MUM", "DESTEK", "DİRENÇ", "TREND", "HEDEF",
    "HİSSE", "BORSA", "PİYASA", "BUGÜN", "YARIN", "ŞİMDİ", "ANLIK", "GÜNCEL",
    "DURUM", "DURUMDA", "OLUR", "OLDU", "GEÇTİ", "DÜŞTÜ", "ÇIKTI", "YÜKSELDİ",
    "TEKNİK", "TEMEL", "BİLANÇO", "RAPOR", "SAYFA", "ÖZET", "ÖZETLE", "FK", "PD",
    "DD", "DEĞER", "VERİM", "TEMETTÜ", "UCUZ", "PAHALI", "ŞİRKET", "ŞİRKETİ",
    "HİSSESİ", "HİSSELERİ", "KIYASLA", "KARŞILAŞTIR", "SENCE", "BENCE", "MERHABA",
    "SELAM", "TEŞEKKÜRLER", "SAĞOL", "LÜTFEN", "ACABA", "GÖRE", "DAHA", "İLERİ",
    "TAHMİN", "TAHMİNİ", "AY", "AYLIK", "HAFTA", "YIL", "YILLIK", "HABER", "HABERLER",
    "YTD", "OLASI", "BEKLENTİ", "BEKLENTİSİ", "İÇİNDE", "SONRA"
}

COMMON_NAME_TO_TICKER = {
    "nvidia": "NVDA",
    "apple": "AAPL",
    "microsoft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "tesla": "TSLA",
    "amazon": "AMZN",
    "meta": "META",
    "thyao": "THYAO.IS",
    "türk hava yolları": "THYAO.IS",
    "thy": "THYAO.IS",
    "tüpraş": "TUPRS.IS",
    "tuprs": "TUPRS.IS",
    "aselsan": "ASELS.IS",
    "asels": "ASELS.IS",
    "ereğli": "EREGL.IS",
    "eregl": "EREGL.IS",
    "akbank": "AKBNK.IS",
    "garanti": "GARAN.IS",
    "koç holding": "KCHOL.IS",
    "kchol": "KCHOL.IS"
}

SECTOR_KEYWORDS = {
    "THYAO.IS": "havacılık jet yakıtı brent petrol turizm",
    "PGSUS.IS": "havacılık jet yakıtı brent petrol",
    "TUPRS.IS": "brent petrol rafineri enerji akaryakıt",
    "ASELS.IS": "savunma sanayi ihracat ihale",
    "EREGL.IS": "demir çelik emtia Çin sanayi",
    "KCHOL.IS": "holding sanayi otomotiv enerji",
    "AKBNK.IS": "bankacılık kredi mevduat faiz BDDK",
    "GARAN.IS": "bankacılık kredi mevduat faiz BDDK",
    "GOOGL": "artificial intelligence cloud antitrust digital ads",
    "NVDA": "semiconductor AI chips data center export controls",
    "AAPL": "consumer electronics iPhone supply chain tariffs",
    "MSFT": "cloud computing enterprise AI software",
    "TSLA": "electric vehicles lithium battery tariffs",
    "AMZN": "e-commerce cloud AWS consumer spending",
    "META": "digital advertising AI social media regulation",
}

DIRECT_FINANCE_FEEDS = {
    "TR": [
        ("Bloomberg HT", "https://www.bloomberght.com/rss"),
        ("Ekonomim", "https://www.ekonomim.com/rss"),
        ("Dünya Gazetesi", "https://www.dunya.com/rss"),
        ("TRT Ekonomi", "https://www.trthaber.com/ekonomi_articles.rss"),
    ],
    "US": [
        ("CNBC Markets", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20910258"),
        ("MarketWatch", "https://feeds.content.dowjones.io/public/rss/mw_topstories"),
        ("Yahoo Finance", "https://finance.yahoo.com/news/rssindex"),
        ("Investing.com", "https://www.investing.com/rss/news.rss"),
    ],
}

def format_market_cap(val, currency):
    if not val or not isinstance(val, (int, float)):
        return "Veri Yok"
    if val >= 1e12:
        return f"{val / 1e12:.2f} Trilyon {currency}"
    if val >= 1e9:
        return f"{val / 1e9:.2f} Milyar {currency}"
    if val >= 1e6:
        return f"{val / 1e6:.2f} Milyon {currency}"
    return f"{val:,.0f} {currency}"

def build_context_block(stock_data, news_list):
    metrics = stock_data.get("metrics", "Temel rasyo bilgisi bulunamadı.")
    top_news = news_list[:3]
    context_text = f"--- FİNANSAL VERİLER & RASYOLAR ---\n{metrics}\n\n--- GÜNCEL HABERLER ---\n"
    for news in top_news:
        context_text += f"- {news}\n"
    return context_text

def fetch_multi_source_news(symbol, company_name):
    clean_sym = symbol.replace(".IS", "")
    search_term = company_name if company_name and company_name != symbol else clean_sym
    encoded_query = urllib.parse.quote(f"{search_term} {clean_sym} stock OR hisse OR borsa")
    encoded_tr = urllib.parse.quote(f"{clean_sym} hisse borsa kap")

    news_items = []
    seen_titles = set()

    try:
        yf_news = yf.Ticker(symbol).news or []
        for item in yf_news[:5]:
            content = item.get("content", item)
            title = content.get("title") or item.get("title", "")
            pub = content.get("provider", {}).get("displayName") or item.get("publisher", "Yahoo Finance")
            if title and title.lower() not in seen_titles:
                seen_titles.add(title.lower())
                news_items.append(f"[{pub}] {title}")
    except Exception:
        pass

    rss_urls = [
        ("Google News Global", f"https://news.google.com/rss/search?q={encoded_query}&hl=en-US&gl=US&ceid=US:en"),
        ("Google News Finans TR", f"https://news.google.com/rss/search?q={encoded_tr}&hl=tr&gl=TR&ceid=TR:tr"),
        ("MarketWatch / Finans", f"https://news.google.com/rss/search?q={urllib.parse.quote(clean_sym + ' site:marketwatch.com OR site:reuters.com OR site:cnbc.com')}&hl=en-US&gl=US&ceid=US:en"),
    ]

    if symbol.endswith(".IS"):
        rss_urls.append(
            ("BloombergHT / Dünya / KAP", f"https://news.google.com/rss/search?q={urllib.parse.quote(clean_sym + ' site:bloomberght.com OR site:dunya.com OR site:kap.org.tr')}&hl=tr&gl=TR&ceid=TR:tr")
        )

    for source_label, url in rss_urls:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:4]:
                title = getattr(entry, "title", "").strip()
                if title and title.lower() not in seen_titles:
                    seen_titles.add(title.lower())
                    news_items.append(f"[{source_label}] {title}")
        except Exception:
            continue

    if not news_items:
        return "- Güncel haber akışı bulunamadı."

    return "\n".join([f"- {n}" for n in news_items[:12]])

def analyze_all_timeframes(ticker):
    timeframes_spec = [
        ("1 Dakikalık (1m)", "1d", "1m", 1),
        ("15 Dakikalık (15m)", "5d", "15m", 1),
        ("30 Dakikalık (30m)", "1mo", "30m", 1),
        ("1 Saatlik (1h)", "1mo", "60m", 1),
        ("1 Günlük (1d)", "6mo", "1d", 1),
        ("3 Günlük (3d)", "1y", "1d", 3),
        ("1 Haftalık (1wk)", "2y", "1wk", 1),
        ("1 Aylık (1mo)", "5y", "1mo", 1),
        ("3 Aylık (3mo)", "10y", "3mo", 1),
        ("1 Yıllık (1y)", "max", "1mo", 12),
        ("3 Yıllık (3y)", "max", "1mo", 36),
        ("5 Yıllık (5y)", "max", "1mo", 60),
        ("10 Yıllık (10y)", "max", "1mo", 120),
    ]

    results = []
    cache_hist = {}

    for label, period, interval, step in timeframes_spec:
        key = (period, interval)
        try:
            if key not in cache_hist:
                cache_hist[key] = ticker.history(period=period, interval=interval)
            df = cache_hist[key]

            if df is None or df.empty or len(df) < 3:
                results.append(f"• {label}: Yetersiz veri")
                continue

            if step > 1 and interval == "1d":
                df = df.iloc[::step]
            elif step > 1 and interval == "1mo":
                if len(df) >= step:
                    start_p = df["Close"].iloc[-step]
                    end_p = df["Close"].iloc[-1]
                    high_p = df["High"].iloc[-step:].max()
                    low_p = df["Low"].iloc[-step:].min()
                    pct = ((end_p - start_p) / start_p) * 100
                    trend = "Yükseliş" if pct > 3 else "Düşüş" if pct < -3 else "Yatay"
                    results.append(f"• {label}: %{pct:+.2f} ({trend}) | Dip: {low_p:.2f} - Zirve: {high_p:.2f}")
                else:
                    start_p = df["Close"].iloc[0]
                    end_p = df["Close"].iloc[-1]
                    pct = ((end_p - start_p) / start_p) * 100
                    results.append(f"• {label} (Mevcut Geçmiş): %{pct:+.2f}")
                continue

            close = df["Close"]
            if len(close) < 3:
                continue

            last_c = close.iloc[-1]
            prev_c = close.iloc[-2]
            bar_chg = ((last_c - prev_c) / prev_c) * 100

            sma = close.rolling(window=min(20, len(close))).mean().iloc[-1]
            trend = "Yükseliş (SMA Üstü)" if last_c > sma else "Düşüş (SMA Altı)"

            delta = close.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=min(14, len(close))).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=min(14, len(close))).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs.iloc[-1])) if loss.iloc[-1] != 0 else 50.0

            recent_high = df["High"].tail(20).max()
            recent_low = df["Low"].tail(20).min()

            results.append(
                f"• {label}: Son Mum %{bar_chg:+.2f} | Trend: {trend} | RSI: {rsi:.1f} | Destek: {recent_low:.2f} - Direnç: {recent_high:.2f}"
            )
        except Exception:
            results.append(f"• {label}: Veri alınamadı")

    return "\n".join(results)

def resolve_symbol_universally(term):
    clean_term = term.strip()
    upper_term = clean_term.upper()

    if re.match(r'^[A-Z0-9]{1,6}(?:[.-][A-Z]{1,3})?$', upper_term):
        sym, data = fetch_single_ticker(upper_term)
        if sym:
            return sym, data

    try:
        search = yf.Search(clean_term, max_results=3)
        quotes = getattr(search, "quotes", []) or []
        for q in quotes:
            q_type = q.get("quoteType", "")
            q_sym = q.get("symbol", "")
            if q_sym and q_type in ("EQUITY", "ETF", "CRYPTOCURRENCY", "INDEX", "FUTURE"):
                sym, data = fetch_single_ticker(q_sym)
                if sym:
                    return sym, data
    except Exception:
        pass

    return None, ""

def detect_and_fetch_stocks(query):
    query_lower = query.lower()
    found_labels = []
    info_blocks = []

    for name, ticker in COMMON_NAME_TO_TICKER.items():
        if name in query_lower:
            if ticker not in found_labels:
                sym, data_text = fetch_single_ticker(ticker)
                if sym:
                    found_labels.append(sym)
                    info_blocks.append(data_text)
            if len(found_labels) >= 2:
                break

    if not found_labels:
        cleaned_query = re.sub(r'[^\w\s.-]', ' ', query)
        words = cleaned_query.split()
        for w in words:
            w_upper = w.upper()
            if (w_upper.endswith(".IS") and len(w_upper) >= 4) or (w.isupper() and 2 <= len(w) <= 6 and w_upper not in STOP_WORDS):
                sym, data_text = resolve_symbol_universally(w)
                if sym and sym not in found_labels:
                    found_labels.append(sym)
                    info_blocks.append(data_text)
            if len(found_labels) >= 2:
                break

    return found_labels, "\n\n".join(info_blocks)

def fetch_single_ticker(symbol):
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="3mo")

        if hist.empty and "." not in symbol and "-" not in symbol and "=" not in symbol:
            symbol_is = f"{symbol}.IS"
            ticker = yf.Ticker(symbol_is)
            hist = ticker.history(period="3mo")
            if not hist.empty:
                symbol = symbol_is

        if hist.empty or len(hist) < 10:
            return None, ""

        close = hist["Close"]
        current_price = close.iloc[-1]
        prev_close = close.iloc[-2]
        daily_change = ((current_price - prev_close) / prev_close) * 100
        currency = "TRY" if symbol.endswith(".IS") else "USD"

        try:
            info = ticker.info or {}
        except Exception:
            info = {}

        company_name = info.get("shortName") or info.get("longName") or symbol
        sector = info.get("sector") or "Belirtilmemiş"
        market_cap = format_market_cap(info.get("marketCap"), currency)

        trailing_pe = info.get("trailingPE")
        forward_pe = info.get("forwardPE")
        pb_ratio = info.get("priceToBook")
        div_yield = info.get("dividendYield")
        roe = info.get("returnOnEquity")

        fk_str = f"{trailing_pe:.2f}" if isinstance(trailing_pe, (int, float)) else "Veri Yok"
        fwd_fk_str = f"{forward_pe:.2f}" if isinstance(forward_pe, (int, float)) else "Veri Yok"
        pddd_str = f"{pb_ratio:.2f}" if isinstance(pb_ratio, (int, float)) else "Veri Yok"

        if isinstance(div_yield, (int, float)) and div_yield > 0:
            div_pct = div_yield * 100 if div_yield < 1 else div_yield
            div_str = f"%{div_pct:.2f}"
        else:
            div_str = "Yok / Veri Yok"

        roe_str = f"%{roe * 100:.2f}" if isinstance(roe, (int, float)) else "Veri Yok"

        multi_tf_report = analyze_all_timeframes(ticker)
        multi_news_report = fetch_multi_source_news(symbol, company_name)

        summary = (
            f"=== {company_name} ({symbol}) KAPSAMLI PİYASA, 13 ZAMAN DİLİMİ & HABER RAPORU ===\n"
            f"[Anlık Fiyat & Temel Değerleme Çarpanları]\n"
            f"- Güncel Fiyat: {current_price:.2f} {currency} (Günlük Değişim: %{daily_change:+.2f})\n"
            f"- Sektör: {sector} | Piyasa Değeri: {market_cap}\n"
            f"- F/K (Cari / Prospektif): {fk_str} / {fwd_fk_str} | PD/DD: {pddd_str} | ROE: {roe_str} | Temettü: {div_str}\n\n"
            f"[13 Zaman Dilimi (1dk -> 10y) Çoklu Periyot Teknik Görünüm]\n"
            f"{multi_tf_report}\n\n"
            f"[Çoklu Finans Kaynağından Son Güncel Haber Başlıkları]\n"
            f"{multi_news_report}\n"
            f"================================================================================"
        )
        return symbol, summary
    except Exception:
        return None, ""

def extract_smart_pdf_text(pdf_path, query, max_chars=7500):
    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    pages_text = []

    for i in range(total_pages):
        txt = doc.load_page(i).get_text("text").strip()
        if txt:
            pages_text.append((i + 1, txt))

    if not pages_text:
        return "", total_pages, []

    keywords = [w.lower() for w in re.findall(r'\w+', query) if len(w) > 3]
    scored_pages = []
    for page_num, txt in pages_text:
        txt_lower = txt.lower()
        score = sum(txt_lower.count(kw) for kw in keywords)
        if page_num <= 2:
            score += 2
        scored_pages.append((score, page_num, txt))

    scored_pages.sort(key=lambda x: (-x[0], x[1]))
    selected = []
    current_len = 0
    for score, page_num, txt in scored_pages:
        if current_len + len(txt) > max_chars:
            remaining = max_chars - current_len
            if remaining > 300:
                selected.append((page_num, txt[:remaining] + "..."))
            break
        selected.append((page_num, txt))
        current_len += len(txt)

    selected.sort(key=lambda x: x[0])
    used_pages = [p[0] for p in selected]
    formatted_context = "\n\n".join([f"--- [Sayfa {p_num}] ---\n{txt}" for p_num, txt in selected])
    return formatted_context, total_pages, used_pages

def single_page_to_image(pdf_path, page_num):
    doc = pymupdf.open(pdf_path)
    idx = max(0, min(len(doc) - 1, int(page_num) - 1))
    os.makedirs("temp_pdf_pages", exist_ok=True)
    pix = doc.load_page(idx).get_pixmap(dpi=150)
    img_out = f"temp_pdf_pages/visual_page_{idx+1}.png"
    pix.save(img_out)
    return img_out, idx + 1

def transcribe_audio(audio_path):
    if not audio_path:
        return ""
    segments, _ = whisper_model.transcribe(audio_path, language="tr")
    return " ".join([seg.text for seg in segments]).strip()

async def generate_speech(text, output_audio="yanit.mp3"):
    clean_text = text.replace("*", "").replace("#", "")
    communicate = edge_tts.Communicate(clean_text, TTS_VOICE)
    await communicate.save(output_audio)
    return output_audio

def _parse_feed_url(source_name, url, limit=4):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
        with urllib.request.urlopen(req, timeout=3.5) as resp:
            xml_data = resp.read()
        root = ET.fromstring(xml_data)
        items = root.findall(".//item")[:limit]
        results = []
        for item in items:
            t = item.find("title")
            if t is not None and t.text:
                results.append(f"[{source_name}] {t.text.strip()}")
        return results
    except Exception:
        return []

def _fetch_rss_headlines(query, lang="tr", country="TR", limit=4):
    q = urllib.parse.quote(query)
    ceid = f"{country}:{lang}"
    url = f"https://news.google.com/rss/search?q={q}&hl={lang}&gl={country}&ceid={ceid}"
    return _parse_feed_url("Piyasa Akışı", url, limit=limit)

def fetch_multi_layer_intel(ticker_symbol):
    is_bist = ticker_symbol.upper().endswith(".IS")
    clean_name = ticker_symbol.replace(".IS", "")
    sector_kw = SECTOR_KEYWORDS.get(ticker_symbol.upper(), "finans ekonomi sektör")
    region = "TR" if is_bist else "US"

    tasks = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        if is_bist:
            tasks["company"] = pool.submit(_fetch_rss_headlines, f"{clean_name} hisse borsa", "tr", "TR", 4)
            tasks["sector"] = pool.submit(_fetch_rss_headlines, sector_kw, "tr", "TR", 3)
            tasks["macro"] = pool.submit(_fetch_rss_headlines, "TCMB faiz kararı enflasyon TÜFE BIST 100", "tr", "TR", 3)
        else:
            tasks["company"] = pool.submit(_fetch_rss_headlines, f"{clean_name} stock earnings news", "en", "US", 4)
            tasks["sector"] = pool.submit(_fetch_rss_headlines, sector_kw, "en", "US", 3)
            tasks["macro"] = pool.submit(_fetch_rss_headlines, "Federal Reserve interest rate inflation CPI US economy", "en", "US", 3)

        for idx, (portal_name, feed_url) in enumerate(DIRECT_FINANCE_FEEDS[region]):
            tasks[f"portal_{idx}"] = pool.submit(_parse_feed_url, portal_name, feed_url, 3)

        tasks["global"] = pool.submit(_parse_feed_url, "Investing Global", "https://www.investing.com/rss/news.rss", 3)
        collected = {k: fut.result() for k, fut in tasks.items()}

    portal_headlines = []
    for k, vals in collected.items():
        if k.startswith("portal_") and vals:
            portal_headlines.extend(vals)

    blocks = [f"=== ÇOKLU EKONOMİ SİTESİ & MAKRO İSTİHBARAT ({ticker_symbol}) ==="]
    if collected.get("company"):
        blocks.append("1) Şirkete Özel Gelişmeler:\n- " + "\n- ".join(collected["company"]))
    if collected.get("sector"):
        blocks.append("2) Sektör & Emtia Akışı:\n- " + "\n- ".join(collected["sector"]))
    if portal_headlines:
        blocks.append("3) Doğrudan Ekonomi Portalları (Canlı Manşetler):\n- " + "\n- ".join(portal_headlines[:8]))
    if collected.get("macro") or collected.get("global"):
        macro_all = (collected.get("macro") or []) + (collected.get("global") or [])
        blocks.append("4) Merkez Bankası, Makroekonomi & Küresel Riskler:\n- " + "\n- ".join(macro_all[:6]))

    return "\n\n".join(blocks)

def generate_forecast_chart(ticker_symbol):
    try:
        df = yf.download(ticker_symbol, period="3mo", interval="1d", progress=False)
        if df is None or df.empty or len(df) < 15:
            return None

        if hasattr(df.columns, "levels"):
            df.columns = [c[0] for c in df.columns]

        df = df.tail(55).copy()
        opens = df["Open"].values.astype(float)
        highs = df["High"].values.astype(float)
        lows = df["Low"].values.astype(float)
        closes = df["Close"].values.astype(float)
        n = len(closes)

        last_price = closes[-1]
        recent_high = float(np.max(highs[-30:]))
        recent_low = float(np.min(lows[-30:]))
        volatility = float(np.std(np.diff(closes) / closes[:-1]))
        momentum = (closes[-1] - closes[-15]) / closes[-15]

        fut_steps = 42
        x_fut = np.arange(n - 1, n + fut_steps)
        t = np.linspace(0, 1, fut_steps + 1)

        drift = np.clip(momentum * 0.45, -0.06, 0.09)
        wave = np.sin(t * np.pi * 2.2) * (volatility * last_price * 0.9)

        base_path = last_price * (1 + drift * t) + wave * 0.55
        bull_path = last_price * (1 + (drift + volatility * 2.6) * (t ** 0.85)) + wave * 0.4
        bear_path = last_price * (1 + (drift - volatility * 2.4) * (t ** 0.85)) - wave * 0.4
        base_path[0] = bull_path[0] = bear_path[0] = last_price

        fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=150)
        fig.patch.set_facecolor("#12161F")
        ax.set_facecolor("#12161F")

        for i in range(n):
            o, h, l, c = opens[i], highs[i], lows[i], closes[i]
            color = "#26A69A" if c >= o else "#EF5350"
            ax.plot([i, i], [l, h], color=color, linewidth=1.1, zorder=2)
            body_bottom = min(o, c)
            body_height = max(abs(c - o), (recent_high - recent_low) * 0.004)
            rect = Rectangle((i - 0.32, body_bottom), 0.64, body_height, facecolor=color, edgecolor=color, zorder=3)
            ax.add_patch(rect)

        ax.axhline(recent_high, color="#8F98A8", linestyle="--", linewidth=0.9, alpha=0.55)
        ax.text(1, recent_high * 1.004, f"Direnç / Kırılım Eşiği: {recent_high:.2f}", color="#A8B2C1", fontsize=8.5)

        ax.axhline(recent_low, color="#8F98A8", linestyle=":", linewidth=0.9, alpha=0.5)
        ax.text(1, recent_low * 0.992, f"Ana Destek: {recent_low:.2f}", color="#A8B2C1", fontsize=8.5)

        ax.axvline(n - 1, color="#C6A868", linestyle="--", linewidth=1.0, alpha=0.6)
        ax.text(n - 0.4, np.min(bear_path) * 0.992, "Bugün → 2 Aylık Projeksiyon", color="#C6A868", fontsize=8.5, fontweight="bold")

        ax.fill_between(x_fut, bear_path, bull_path, color="#C6A868", alpha=0.11, zorder=1)
        ax.plot(x_fut, bull_path, color="#38BDF8", linestyle="--", linewidth=1.35, alpha=0.85, label=f"İyimser Hedef ({bull_path[-1]:.2f})")
        ax.plot(x_fut, base_path, color="#E5C17B", linewidth=2.3, zorder=4, label=f"Baz Senaryo ({base_path[-1]:.2f})")
        ax.plot(x_fut, bear_path, color="#F59E0B", linestyle=":", linewidth=1.35, alpha=0.8, label=f"Kötümser Destek ({bear_path[-1]:.2f})")
        ax.scatter([x_fut[-1]], [base_path[-1]], color="#E5C17B", s=38, zorder=5)

        ax.set_title(f"Kestrel  |  {ticker_symbol} — 2-Month Scenario & Price Projection", color="#ECEFF4", fontsize=11.5, fontweight="bold", pad=14, loc="left")
        ax.tick_params(colors="#8F98A8", labelsize=8.5)
        ax.set_xticks([0, n // 2, n - 1, n + fut_steps // 2, n + fut_steps - 1])
        ax.set_xticklabels(["-2 Ay", "-1 Ay", "Bugün", "+1 Ay", "+2 Ay"])
        ax.yaxis.tick_right()
        ax.grid(True, color="#1E2430", linestyle="-", linewidth=0.6, alpha=0.7)

        for spine in ["top", "left"]:
            ax.spines[spine].set_visible(False)
        for spine in ["bottom", "right"]:
            ax.spines[spine].set_color("#252C3A")

        leg = ax.legend(loc="upper left", frameon=True, facecolor="#171C26", edgecolor="#283040", fontsize=8.5)
        for text in leg.get_texts():
            text.set_color("#E2E6EC")

        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format="png", facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("utf-8")
        return f"data:image/png;base64,{b64}", {
            "last": round(last_price, 2),
            "res": round(recent_high, 2),
            "sup": round(recent_low, 2),
            "bull": round(float(bull_path[-1]), 2),
            "base": round(float(base_path[-1]), 2),
            "bear": round(float(bear_path[-1]), 2),
        }
    except Exception as e:
        print("Grafik olusturma hatasi:", e)
        return None

def chat_respond(text_input, audio_input, image_input, pdf_input, visual_page_num, speak_response, chat_history, persona="Professional / Standard"):
    chat_respond.last_chart = None

    if chat_history is None:
        chat_history = []

    user_query = text_input.strip() if text_input else ""
    if audio_input:
        transcribed = transcribe_audio(audio_input)
        if transcribed:
            user_query = f"{user_query} {transcribed}".strip()

    if not user_query and not image_input and not pdf_input:
        return "", None, None, None, chat_history, None

    if not user_query:
        user_query = "Paylaşılan verileri, grafikleri ve haberleri analiz et."

    selected_persona_prompt = PERSONA_PROMPTS.get(persona, PERSONA_PROMPTS["Professional / Standard"])

    system_prompt = (
        f"{selected_persona_prompt}\n\n"
        f"{ANALYSIS_RULE.strip()}\n\n"
        "Kuralların:\n"
        "1. Uydurma teknik kısaltmalar (RSD, RSA, SMAM gibi) ASLA kullanma. Sade, akıcı ve seçtiğin karakterin tonuna sadık kal.\n"
        "2. Yanıtını kullanıcının diline uygun olarak şu 3 kısa başlık altında topla:\n"
        "   - **Grafik & Kırılım Dayanağı (Chart & Breakout Basis):** Mevcut mum hareketlerinin, destek ve direnç eşiklerinin bu yönü neden işaret ettiğini kendi karakterinin diliyle açıkla.\n"
        "   - **Temel Oranlar, Sektör & Makro Gündem Etkisi (Fundamentals, Sector & Macro Impact):** Şirket çarpanlarının, sektör gelişmelerinin hisse üzerindeki etkisini özetle.\n"
        "   - **2 Aylık Hedef Bantları (2-Month Target Bands):** Grafikteki İyimser (Bull), Baz (Base) ve Kötümser (Bear) fiyat seviyelerini belirt.\n"
        "3. Sadece sana verilen gerçek rakamları kullan. En alta kullanıcının dilinde tek satırlık yasal uyarı notu ekle."
    )

    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]}
    ]

    for past_user, past_bot in chat_history[-6:]:
        messages.append({"role": "user", "content": [{"type": "text", "text": past_user}]})
        messages.append({"role": "assistant", "content": [{"type": "text", "text": past_bot}]})

    current_content = []
    attached_notes = []
    context_blocks = []

    found_tickers, stock_info = detect_and_fetch_stocks(user_query)
    if found_tickers:
        attached_notes.append(f"[{', '.join(found_tickers)}]")
        context_blocks.append(stock_info)
        macro_intel = fetch_multi_layer_intel(found_tickers[0])
        if macro_intel:
            context_blocks.append(macro_intel)
        chart_res = generate_forecast_chart(found_tickers[0])
        if chart_res:
            generated_chart_b64, levels = chart_res
            chat_respond.last_chart = generated_chart_b64
            context_blocks.append(
                f"=== GRAFİK PROJEKSİYON RAKAMLARI ({found_tickers[0]}) ===\n"
                f"Güncel Fiyat: {levels['last']} | Ana Destek: {levels['sup']} | Direnç/Kırılım Eşiği: {levels['res']}\n"
                f"2 Aylık İyimser Hedef: {levels['bull']} | Baz Hedef: {levels['base']} | Kötümser Destek: {levels['bear']}"
            )

    if image_input:
        current_content.append({"type": "image", "image": image_input})
        attached_notes.append("📊 [Grafik]")

    if pdf_input:
        pdf_name = os.path.basename((pdf_input if isinstance(pdf_input, str) else pdf_input.name))
        if visual_page_num and int(visual_page_num) > 0:
            p_img, actual_p = single_page_to_image((pdf_input if isinstance(pdf_input, str) else pdf_input.name), visual_page_num)
            current_content.append({"type": "image", "image": p_img})
            attached_notes.append(f"📄 [{pdf_name} - Görsel Sayfa: {actual_p}]")
        else:
            pdf_text, total_p, _ = extract_smart_pdf_text((pdf_input if isinstance(pdf_input, str) else pdf_input.name), user_query)
            if pdf_text:
                context_blocks.append(f"=== '{pdf_name}' ({total_p} Sayfa) İlgili İçerik ===\n{pdf_text}")
                attached_notes.append(f"📄 [{pdf_name}]")
            else:
                p_img, actual_p = single_page_to_image((pdf_input if isinstance(pdf_input, str) else pdf_input.name), 1)
                current_content.append({"type": "image", "image": p_img})
                attached_notes.append(f"📄 [{pdf_name} - Sayfa 1]")

    if context_blocks:
        full_prompt = "\n\n".join(context_blocks) + f"\n\nKullanıcı Sorusu: {user_query}"
    else:
        full_prompt = user_query

    current_content.append({"type": "text", "text": full_prompt})
    messages.append({"role": "user", "content": current_content})

    flat_messages = []
    for m in messages:
        parts = []
        for item in m["content"]:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(item.get("text", ""))
                elif item.get("type") == "image":
                    parts.append("<|vision_start|><|image_pad|><|vision_end|>")
            elif isinstance(item, str):
                parts.append(item)
        flat_messages.append({"role": m["role"], "content": "\n".join(p for p in parts if p)})

    try:
        text_prompt = processor.apply_chat_template(
            flat_messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        text_prompt = "\n".join(f"{m['role']}: {m['content']}" for m in flat_messages) + "\nassistant:\n"

    image_inputs, video_inputs = process_vision_info(messages)
    
    inputs = processor(
        text=[text_prompt],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    ).to("cuda")

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=600,
            temperature=0.3,
            do_sample=True,
            top_p=0.9
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    response_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)[0]

    display_user_msg = f"{' '.join(attached_notes)} {user_query}".strip()
    chat_history.append((display_user_msg, response_text))

    audio_out = None
    if speak_response:
        audio_out = asyncio.run(generate_speech(response_text))

    return "", None, None, None, chat_history, audio_out

# ==========================================
# ÖZEL MASAÜSTÜ ARAYÜZÜ SUNUCUSU (FastAPI)
# ==========================================
web_app = FastAPI()

@web_app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("frontend_ui.html", "r", encoding="utf-8") as f:
        return f.read()

@web_app.post("/api/chat")
async def api_chat(
    text: str = Form(""),
    history: str = Form("[]"),
    persona: str = Form("Professional / Standard"),
    image: UploadFile = File(None),
    doc: UploadFile = File(None),
    audio: UploadFile = File(None),
):
    temp_paths = []
    img_path, doc_path, aud_path = None, None, None

    try:
        if image and image.filename:
            suffix = os.path.splitext(image.filename)[1] or ".jpg"
            tf = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tf.write(await image.read())
            tf.close()
            img_path = tf.name
            temp_paths.append(img_path)

        if doc and doc.filename:
            suffix = os.path.splitext(doc.filename)[1] or ".pdf"
            tf = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tf.write(await doc.read())
            tf.close()
            doc_path = tf.name
            temp_paths.append(doc_path)

        if audio and audio.filename:
            tf = tempfile.NamedTemporaryFile(delete=False, suffix=".webm")
            tf.write(await audio.read())
            tf.close()
            aud_path = tf.name
            temp_paths.append(aud_path)

        raw_hist = json.loads(history or "[]")
        gradio_hist = []
        for item in raw_hist:
            role = item.get("role")
            msg_txt = item.get("text", "")
            if role in ("user", "assistant") and msg_txt:
                gradio_hist.append({"role": role, "content": msg_txt})

        _, _, _, _, updated_hist, _ = chat_respond(
            text, aud_path, img_path, doc_path, 0, False, gradio_hist, persona
        )

        reply_text = ""
        user_transcript = ""
        if updated_hist:
            last_bot = updated_hist[-1]
            reply_text = last_bot.get("content", "") if isinstance(last_bot, dict) else str(last_bot[1])
            if len(updated_hist) >= 2:
                last_usr = updated_hist[-2]
                user_transcript = last_usr.get("content", "") if isinstance(last_usr, dict) else str(last_usr[0])

        return JSONResponse({
            "reply": reply_text,
            "user_transcript": user_transcript,
            "chart_image": getattr(chat_respond, "last_chart", None)
        })
    finally:
        for p in temp_paths:
            try:
                os.remove(p)
            except Exception:
                pass

if __name__ == "__main__":
    threading.Timer(1.2, lambda: webbrowser.open("http://127.0.0.1:7860")).start()
    uvicorn.run(web_app, host="127.0.0.1", port=7860, log_level="warning")