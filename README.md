# Lecture Lab — Ollama edition

A local-first lecture study assistant built with Flask, Ollama, Whisper and SQLite.

## Features
- Audio transcription with local Whisper (MP3/WAV/M4A)
- Text and PDF/DOCX/TXT/Markdown/image inputs
- Ollama-generated summaries, detailed notes, quizzes, flashcards, two-speaker podcast scripts, stories and study chat
- Browser text-to-speech for podcast/story playback
- SQLite lecture history
- Dark responsive interface
- Output-language field: enter a language name (for example Tamil, Telugu, Spanish, Arabic) or `same`

## 1. Requirements
- Python 3.10–3.12 recommended
- Ollama installed and running
- At least one Ollama chat model installed
- FFmpeg installed and available on PATH for Whisper audio support

Check Ollama:
```powershell
ollama list
```
Install a model if needed (example):
```powershell
ollama pull llama3.2
```

## 2. Install Python packages
Open PowerShell in this project folder:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Configure Ollama
Copy `.env.example` to `.env`:
```powershell
Copy-Item .env.example .env
```
Edit `.env` and set `OLLAMA_MODEL` to the exact model shown by `ollama list`, e.g. `llama3.2:latest` or `qwen2.5:7b`.

Recommended: use a capable instruct model that fits your RAM/VRAM. Larger models generally provide better note structure and reasoning but take longer.

## 4. Run
In one terminal, ensure Ollama is running:
```powershell
ollama serve
```
If it is already running as a Windows service, do not start a second server.

In another terminal:
```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```
Open http://127.0.0.1:5000

## 5. Important accuracy notes
- The system prompt now prioritizes source-faithful answers and asks the model not to invent unsupported details.
- Select `same` to retain the lecture language, or type the desired output language in the language field.
- Audio language controls Whisper transcription; output language controls generated study materials.
- Whisper and Ollama are pretrained models. This project does **not** fine-tune model weights. Real fine-tuning requires a curated dataset of lecture/transcript pairs, target notes and evaluation examples. A prompt or Modelfile changes behavior, not model weights.
- Generated content quality still depends on recording clarity, transcription quality, chosen Ollama model and the accuracy of the source.
- The browser's available speech voices depend on voices installed on the computer.

## 6. Troubleshooting
- `Ollama is not available`: run `ollama list`, verify `OLLAMA_URL`, and set `OLLAMA_MODEL` to a listed model.
- Slow generation: choose a smaller model or reduce the lecture length.
- Audio errors: install FFmpeg and check that `ffmpeg -version` works in PowerShell.
- Scanned PDF/image OCR: install Tesseract and the required language packs, or use a vision-capable Ollama model for images.
