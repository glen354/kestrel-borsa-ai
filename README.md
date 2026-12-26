# KestreL — Borsa AI (Prototip)

**KestreL**, Türkçe finans ve borsa analizi için geliştirilmiş çok modlu (görsel, ses ve metin) bir yapay zeka asistanı prototipidir. **Qwen2-VL-7B-Instruct + LoRA**, **Faster-Whisper**, **Edge-TTS**, **yfinance** ve **FastAPI** altyapısını bir araya getirerek hisse senedi grafikleri, temel göstergeler ve haber akışlarını yorumlar.

> **Durum:** Prototip (Erken Aşama Geliştirme)
> **Uyarı:** Bu proje yalnızca eğitim ve araştırma amaçlı bir prototiptir. Üretilen analizler **yatırım tavsiyesi değildir (YTD)**.

## Özellikler

- **Çok Modlu Analiz:** Grafik görselleri, PDF/bilanço belgeleri ve metin sorularını birlikte işler.
- **10 Farklı Analist Personası:** Standart/Profesyonel, Sert Analist, Temkinli & Defansif, Makro Uzmanı, Değer Yatırımcısı (Buffett Tarzı), Skalp & Momentumcu, Sorgulatan Eğitmen, Kinci Realist, Kantitatif Analist ve Teknoloji Vizyoneri.
- **Canlı Piyasa ve Haber Akışı:** `yfinance` verileri ve çoklu RSS haber kaynakları ile 13 zaman diliminde teknik/temel değerlendirme.
- **Sesli Etkileşim:** `faster-whisper` ile ses tanıma ve `edge-tts` (`tr-TR-AhmetNeural`) ile sesli yanıt.
- **Özel Web Arayüzü:** Sohbet geçmişi, oturum sabitleme/yeniden adlandırma/dışa aktarma, görsel yükleme ve kamera desteği sunan `frontend_ui.html` arayüzü.

## Proje Yapısı

- `app.py` — FastAPI arka ucu, model yükleme ve analiz servisi
- `frontend_ui.html` — Özel web arayüzü
- `KestreL.jpg` — Proje logosu/görseli
- `create_dataset.py`, `generate_dataset.py`, `generate_chart_dataset.py` — Veri seti hazırlama betikleri
- `train.py`, `train_vision_qlora.py` — Qwen2-VL-7B LoRA/QLoRA eğitim betikleri
- `train_qlora.py` — Önceki metin tabanlı DeepSeek-R1-Distill-Llama-8B QLoRA eğitim betiği
- `test_model.py` — Model test betiği
- `borsa_dataset.jsonl`, `borsa_vision_dataset.jsonl`, `borsa_vision_dataset_v2.jsonl`, `train_dataset.jsonl` — Eğitim veri setleri

> **Not:** Sanal ortam (`venv_qlora/`), eğitilmiş LoRA ağırlıkları (`my_borsa_lora_model/`, `my_borsa_vision_lora/`, `borsa_deepseek_qlora/`), ara checkpoint klasörleri ve üretilen grafik görselleri (`grafikler/`, `grafikler_v2/`) boyutları nedeniyle `.gitignore` ile depo dışında tutulmuştur.

## Kurulum (Yerel)

1. Bağımlılıkları yükleyin:
   ```bash
   pip install -r requirements.txt
   ```
2. Eğitilmiş LoRA adaptör klasörünün (`./my_borsa_vision_lora` veya 2. tur sonrası `./my_borsa_vision_lora_v2`) proje kök dizininde bulunduğundan emin olun.
3. Uygulamayı başlatın:
   ```bash
   python app.py
   ```
