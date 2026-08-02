# 🕶️ AI Translator Glasses

Real-time speech transcription and translation on wearable smart glasses — built to improve accessibility and communication, especially for people who are deaf or hard of hearing.

> **Graduation Project — B.Sc. Computer Engineering, German Jordanian University (2024/2025)**
> **Team:** [Zaid Shawakfeh](https://github.com/SHAWAKFEH) · [Abdel Rahman Aldwary](https://github.com/AbdelRahman2463) · Ahmad Alsaket
> **Supervisor:** Dr. Nadia Al-Rousan

---

## 📖 Overview

The system runs on a **Raspberry Pi Zero 2 W** and supports three modes, each an independent executable:

| Mode | Description | Speech Engine |
|------|-------------|---------------|
| **A — Translation** | English speech → translated into a selected target language | Picovoice Leopard |
| **B — Captions** | Real-time on-device captions for deaf/hard-of-hearing users | Picovoice Leopard |
| **C — Foreign → English** | Non-English speech → translated into English | Vosk |

Speech is captured with **Voice Activity Detection (VAD)** to filter out silence and background noise, refined with a high-pass filter, then transcribed and translated. An **OLED display** shows results in real time with smart text-wrapping, and translations are cached to reduce latency and API calls.

---

## 📊 Performance Results

Benchmarked across varied real-world environments:

| Engine | Task | WER | Avg Latency |
|--------|------|-----|-------------|
| **Picovoice Leopard** | English transcription (Modes A & B) | **12.1%** | 1.9–2.3s |
| **Vosk** | Foreign language transcription (Mode C) | **15.3%** | 1.9–2.3s |

Translation caching and retry logic ensure reliable operation even under unstable network conditions.

---

## 🛠️ Hardware

- Raspberry Pi Zero 2 W
- SH1106 OLED display (I2C)
- USB Microphone
- Push button + LED (optional, for on-device controls)

---

## ⚙️ Setup

**1. Clone and install dependencies**
```bash
git clone https://github.com/SHAWAKFEH/AI-translator-glasses.git
cd AI-translator-glasses
pip install -r requirements.txt
```

**2. Set your API keys as environment variables** (never commit real keys)
```bash
export LEOPARD_ACCESS_KEY="your_picovoice_leopard_key"
export GOOGLE_API_KEY="your_google_translate_api_key"
```

**3. For Mode C — set your Vosk model path**
```bash
export VOSK_MODEL_PATH="/path/to/your/vosk-model"
# Download models from https://alphacephei.com/vosk/models
```

**4. (Optional) Customize settings** by copying the example config
```bash
cp config/translation_config.example.json config/translation_config.json
```

**5. Run a mode**
```bash
python src/mode_a_translation.py   # English → target language
python src/mode_b_captions.py      # Real-time captions
python src/mode_c_foreign_to_english.py  # Foreign → English
```

---

## 📁 Project Structure

```
AI-translator-glasses/
├── src/
│   ├── mode_a_translation.py           # English → target language
│   ├── mode_b_captions.py              # Real-time captions (deaf/HoH)
│   └── mode_c_foreign_to_english.py    # Foreign language → English
├── config/
│   └── translation_config.example.json # Config template (no secrets)
├── docs/
│   └── GP_final_documentation.docx     # Full graduation project report
├── requirements.txt
└── .gitignore
```

---

## 🔒 Security Notes

- API keys are **never stored in config files** — always passed as environment variables
- `config/translation_config.json` (your local copy with settings) is gitignored
- Vosk model path is configurable via `VOSK_MODEL_PATH` environment variable

---

## 📦 Dependencies

```
pvleopard        # Picovoice Leopard ASR (Modes A & B)
pyaudio          # Audio capture
webrtcvad        # Voice Activity Detection
numpy            # Signal processing
requests         # Google Translate API
luma.oled        # SH1106 OLED display
luma.core
Pillow
vosk             # On-device ASR (Mode C)
sounddevice      # Audio capture (Mode C)
```

---

## 📄 Full Report

See [`docs/GP_final_documentation.docx`](docs/GP_final_documentation.docx) for the complete graduation project documentation.

---

## 👥 Authors

- **Zaid Shawakfeh** — [@SHAWAKFEH](https://github.com/SHAWAKFEH)
- **Abdel Rahman Aldwary** — [@AbdelRahman2463](https://github.com/AbdelRahman2463)
- **Ahmad Alsaket**

*Graduation project, B.Sc. Computer Engineering — German Jordanian University, 2024/2025*
*Supervised by Dr. Nadia Al-Rousan*
