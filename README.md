# KestreL — Stock & Finance AI (Prototype)

**KestreL** is a multimodal (vision, audio, and text) AI assistant prototype built for Turkish finance and stock market analysis. It combines **Qwen2-VL-7B-Instruct + LoRA**, **Faster-Whisper**, **Edge-TTS**, **yfinance**, and **FastAPI** to interpret stock charts, fundamental indicators, and news feeds.

> **Status:** Prototype (Early-Stage Development)
> **Disclaimer:** This project is strictly a prototype for educational and research purposes. Generated analyses are **not investment advice**.

## Features

- **Multimodal Analysis:** Processes chart images, PDF/financial statements, and text prompts together.
- **10 Analyst Personas:** Standard/Professional, Strict Analyst, Cautious & Defensive, Macro Expert, Value Investor (Buffett Style), Scalp & Momentum Trader, Socratic Educator, Cynical Realist, Quantitative Analyst, and Tech Visionary.
- **Live Market & News Feed:** Technical and fundamental evaluation across 13 timeframes using `yfinance` data and multiple RSS news sources.
- **Voice Interaction:** Speech recognition with `faster-whisper` and voice output with `edge-tts` (`tr-TR-AhmetNeural`).
- **Custom Web Interface:** Planned `frontend_ui.html` interface with chat history, session pinning/renaming/exporting, image upload, and camera support.

## Project Structure

- `KestreL.jpg` — Project logo
- `generate_dataset.py` — Generates the 10-persona text dataset (`train_dataset.jsonl`)
- `generate_chart_dataset.py` — Downloads market data via `yfinance` and creates TradingView-style candlestick + volume + SMA + RSI(14) chart datasets
- `train.py` — Qwen2-VL-7B LoRA text fine-tuning script
- `train_vision_qlora.py` — Qwen2-VL-7B round-2 QLoRA vision fine-tuning script (saves to `./my_borsa_vision_lora_v2`)
- `train_qlora.py` — Legacy text-only DeepSeek-R1-Distill-Llama-8B QLoRA training script
- `test_model.py` — Inference test script for the DeepSeek-R1 LoRA model
- `train_dataset.jsonl` — Normalized 16-row training dataset (`instruction`, `input`, `output`)
- `requirements.txt` — Python dependencies

> **Note:** Virtual environments (`venv_qlora/`), trained LoRA weights (`my_borsa_lora_model/`, `my_borsa_vision_lora/`, `my_borsa_vision_lora_v2/`, `borsa_deepseek_qlora/`), intermediate checkpoints, and generated chart folders (`grafikler/`, `grafikler_v2/`) are excluded via `.gitignore`.

## Local Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Make sure the trained LoRA adapter directory (`./my_borsa_vision_lora` or `./my_borsa_vision_lora_v2` after round 2) is placed in the project root.
3. Run the training or test scripts:
   ```bash
   python train.py
   python test_model.py
   ```
