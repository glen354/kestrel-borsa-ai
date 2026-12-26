import os
import re
import asyncio
import urllib.parse
import torch
import pymupdf
import yfinance as yf
import feedparser
import gradio as gr
import edge_tts
from faster_whisper import WhisperModel
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel
from qwen_vl_utils import process_vision_info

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

def fetch_multi_source_news(symbol, company_name):
    """
    Tek bir kaynağa bağlı kalmadan Yahoo Finance, Google News (TR/EN),
    MarketWatch ve finansal RSS kaynaklarından son haber başlıklarını toplar.
    """
    clean_sym = symbol.replace(".IS", "")
    search_term = company_name if company_name and company_name != symbol else clean_sym
    encoded_query = urllib.parse.quote(f"{search_term} {clean_sym} stock OR hisse OR borsa")
    encoded_tr = urllib.parse.quote(f"{clean_sym} hisse borsa kap")

    news_items = []
    seen_titles = set()

    # 1. Kaynak: Yahoo Finance API Haberleri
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

    # 2. Kaynak: Çoklu RSS Haber Akışları (Global + Türkiye Finans Kaynakları)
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
    """
    1dk, 15dk, 30dk, 1s, 1g, 3g, 1h, 1a, 3a, 1y, 3y, 5y ve 10y olmak üzere
    13 farklı zaman diliminde trend, değişim, RSI ve destek/direnç analizi yapar.
    """
    # Yahoo Finance'ten maksimum veriyi çekip zaman dilimlerini türetiyoruz (hızlı ve bloklanmaz)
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

            # Çoklu periyot gruplaması (3g, 1y, 3y, 5y, 10y için)
            if step > 1 and interval == "1d":
                df = df.iloc[::step]
            elif step > 1 and interval == "1mo":
                # Son N aylık pencere performansı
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

            # Kısa RSI hesabı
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
    cleaned_query = re.sub(r'[^\w\s.-]', ' ', query)
    words = cleaned_query.split()

    candidates = []
    for w in words:
        w_upper = w.upper().split(".")[0]
        if len(w) >= 2 and w_upper not in STOP_WORDS:
            candidates.append(w)

    for i in range(len(words) - 1):
        w1_up = words[i].upper()
        w2_up = words[i+1].upper()
        if w1_up not in STOP_WORDS and w2_up not in STOP_WORDS:
            candidates.append(f"{words[i]} {words[i+1]}")

    candidates.sort(key=lambda x: (0 if x.isupper() and len(x) <= 6 else 1))

    found_labels = []
    info_blocks = []
    checked = set()

    for cand in candidates:
        cand_key = cand.lower()
        if cand_key in checked:
            continue
        checked.add(cand_key)

        sym, data_text = resolve_symbol_universally(cand)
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

        # 13 Zaman Dilimi Teknik Analiz
        multi_tf_report = analyze_all_timeframes(ticker)

        # Çoklu Kaynaktan Güncel Haberler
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

def chat_respond(text_input, audio_input, image_input, pdf_input, visual_page_num, speak_response, chat_history):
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

    system_prompt = (
        "Sen kıdemli bir kantitatif finans, teknik analiz ve temel değerleme uzmanısın. "
        "Sana verilen 13 farklı zaman dilimindeki (1 dakikalıktan 10 yıllığa kadar) teknik göstergeleri, "
        "temel çarpanları (F/K, PD/DD, ROE), yüklenen grafikleri/PDF'leri ve çoklu kaynaktan çekilen son haber başlıklarını sentezle. "
        "Eğer kullanıcı 2 aylık olası fiyat tahmini veya gelecek beklentisi sorarsa:\n"
        "1) Yanıtının başına ve sonuna mutlaka '⚠️ YATIRIM TAVSİYESİ DEĞİLDİR (YTD) - İstatistiksel ve teknik senaryo analizidir.' uyarısını ekle.\n"
        "2) Kısa, orta ve uzun vadeli grafik trendleri ile güncel haber akışını birleştirerek 2 aylık dönem için 3 net senaryo sun: "
        "İyimser Senaryo (Boğa Hedef Bandı), Baz Senaryo (Yatay/Dengeli Bant) ve Kötümser Senaryo (Ayı Destek Bandı)."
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
        attached_notes.append(f"📈 [{', '.join(found_tickers)} 13-Periyot + Çoklu Haber]")
        context_blocks.append(stock_info)

    if image_input:
        current_content.append({"type": "image", "image": image_input})
        attached_notes.append("📊 [Grafik]")

    if pdf_input:
        pdf_name = os.path.basename(pdf_input.name)
        if visual_page_num and int(visual_page_num) > 0:
            p_img, actual_p = single_page_to_image(pdf_input.name, visual_page_num)
            current_content.append({"type": "image", "image": p_img})
            attached_notes.append(f"📄 [{pdf_name} - Görsel Sayfa: {actual_p}]")
        else:
            pdf_text, total_p, _ = extract_smart_pdf_text(pdf_input.name, user_query)
            if pdf_text:
                context_blocks.append(f"=== '{pdf_name}' ({total_p} Sayfa) İlgili İçerik ===\n{pdf_text}")
                attached_notes.append(f"📄 [{pdf_name}]")
            else:
                p_img, actual_p = single_page_to_image(pdf_input.name, 1)
                current_content.append({"type": "image", "image": p_img})
                attached_notes.append(f"📄 [{pdf_name} - Sayfa 1]")

    if context_blocks:
        full_prompt = "\n\n".join(context_blocks) + f"\n\nKullanıcı Sorusu: {user_query}"
    else:
        full_prompt = user_query

    current_content.append({"type": "text", "text": full_prompt})
    messages.append({"role": "user", "content": current_content})

    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text_prompt],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    ).to("cuda")

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=700, temperature=0.3)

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

# Gradio Sohbet Arayüzü
with gr.Blocks(title="Kişisel Borsa & Finans AI Asistanı", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 📈 Kişisel Borsa & Finans Yapay Zeka Asistanı")
    gr.Markdown("13 zaman dilimi (1dk–10y), çoklu kaynak haber akışı ve 2 aylık senaryo bazlı fiyat tahmini (YTD) aktif.")

    with gr.Row():
        with gr.Column(scale=1):
            image_box = gr.Image(type="filepath", label="📊 Grafik Resmi (PNG/JPG)")
            pdf_box = gr.File(label="📄 Bilanço / KAP Raporu (PDF)", file_types=[".pdf"])
            visual_page_box = gr.Number(
                label="🔍 Sadece Grafik/Şema Sayfası Görsel Okunsun",
                value=0,
                precision=0
            )
            audio_box = gr.Audio(sources=["microphone"], type="filepath", label="🎙️ Sesli Komut")
            speak_chk = gr.Checkbox(label="🔊 Yanıtları Sesli Oku", value=True)
            output_audio = gr.Audio(label="Son Yanıtın Sesi", autoplay=True)
            clear_btn = gr.Button("🗑️ Sohbet Geçmişini Temizle", variant="secondary")

        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="Sohbet Geçmişi", height=580)
            with gr.Row():
                text_box = gr.Textbox(
                    label="Mesajınız",
                    placeholder="Örn: NVDA veya THYAO için tüm zaman dilimlerini ve son haberleri yorumlayıp 2 aylık olası fiyat tahmini (YTD) yap.",
                    scale=4
                )
                submit_btn = gr.Button("Gönder", variant="primary", scale=1)

    submit_btn.click(
        fn=chat_respond,
        inputs=[text_box, audio_box, image_box, pdf_box, visual_page_box, speak_chk, chatbot],
        outputs=[text_box, audio_box, image_box, pdf_box, chatbot, output_audio]
    )
    text_box.submit(
        fn=chat_respond,
        inputs=[text_box, audio_box, image_box, pdf_box, visual_page_box, speak_chk, chatbot],
        outputs=[text_box, audio_box, image_box, pdf_box, chatbot, output_audio]
    )

    clear_btn.click(lambda: ([], None), outputs=[chatbot, output_audio])

if __name__ == "__main__":
    demo.launch(inbrowser=True)