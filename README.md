<p align="center">
  <img src="KestreL.png" alt="KestreL Logo" width="220" />
</p>

# KestreL — Stock & Finance AI (Prototype)

**KestreL** is a multimodal (vision, audio, and text) AI assistant prototype built for Turkish finance and stock market analysis. It combines **Qwen2-VL-7B-Instruct + LoRA**, **Faster-Whisper**, **Edge-TTS**, **yfinance**, and **FastAPI** to interpret stock charts, fundamental indicators, and news feeds.

> **Status:** Prototype (Early-Stage Development)
> **Disclaimer:** This project is strictly a prototype for educational and research purposes. Generated analyses are **not investment advice**.

## Features

- **Multimodal Analysis:** Processes chart images, PDF/financial statements, and text prompts together.
- **10 Analyst Personas:** Standard/Professional, Strict Analyst, Cautious & Defensive, Macro Expert, Value Investor (Buffett Style), Scalp & Momentum Trader, Socratic Educator, Cynical Realist, Quantitative Analyst, and Tech Visionary.
- **Live Market & News Feed:** Technical and fundamental evaluation across 13 timeframes using `yfinance` data and multiple RSS news sources.
- **Voice Interaction:** Speech recognition with `faster-whisper` and voice output with `edge-tts` (`tr-TR-AhmetNeural`).
- **Custom Web Interface:** `frontend_ui.html` interface with chat history, session pinning/renaming/exporting, image upload, and camera support.

## Project Structure

- `app.py` — FastAPI backend, model loading, and analysis service
- `frontend_ui.html` — Custom web interface
- `KestreL.png` — Project logo
- `requirements.txt` — Python dependencies
- `training/` — Dataset generation, QLoRA/LoRA training, and test scripts (`create_dataset.py`, `generate_dataset.py`, `generate_chart_dataset.py`, `train.py`, `train_qlora.py`, `train_vision_qlora.py`, `test_model.py`)
- `datasets/` — Training datasets (`borsa_dataset.jsonl`, `borsa_vision_dataset.jsonl`, `borsa_vision_dataset_v2.jsonl`, `train_dataset.jsonl`)
- `legacy/` — Backup and utility patch scripts (`app_backup_before_speed.py`, `fast_patch.py`, `fix_clean.py`)

> **Note:** Virtual environments (`venv_qlora/`), trained LoRA weights (`my_borsa_lora_model/`, `my_borsa_vision_lora/`, `my_borsa_vision_lora_v2/`, `borsa_deepseek_qlora/`), intermediate checkpoints, and generated chart folders (`grafikler/`, `grafikler_v2/`) are excluded via `.gitignore`.

## Local Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Make sure the trained LoRA adapter directory (`./my_borsa_vision_lora` or `./my_borsa_vision_lora_v2` after round 2) is placed in the project root.
3. Start the application:
   ```bash
   python app.py
   ```

## License

Copyright (c) 2026 Oğuz CANBAŞ (`glen354`).

- **Non-Commercial Use:** Free to download, copy, modify, build upon, and share for personal, educational, research, or other non-commercial purposes (keeping the copyright and license notice intact).
- **Commercial Use:** Selling, monetizing, or building revenue-generating products/services based on this code requires a **separate written commercial license agreement** (including royalty or revenue-share terms) with the copyright holder.
- **Commercial Licensing Contact:** [ogzcnbs1646@gmail.com](mailto:ogzcnbs1646@gmail.com)

See the [LICENSE](LICENSE) file for full terms.
