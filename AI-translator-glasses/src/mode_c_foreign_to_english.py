#!/usr/bin/env python3
"""
Mode C: Non-English (e.g. German) speech -> translated into English.
Uses Vosk for on-device speech recognition and Google Translate for translation.
"""

import os
from collections import deque
import sounddevice as sd
import vosk
import sys
import json
import platform
import asyncio
import requests
import time
from typing import Optional, Tuple
import logging

# ---- OLED (SH1106) ----
from luma.core.interface.serial import i2c
from luma.oled.device import sh1106
from luma.core.render import canvas
from PIL import ImageFont, ImageDraw

# ======== CONFIGURATION ========
class Config:
    # Audio Settings
    DEVICE_INDEX = 0
    BLOCKSIZE = 1024
    DESIRED_SAMPLERATE = 16000
    SHOW_PARTIAL = False

    # Translation Settings
    API_KEY = os.environ.get("GOOGLE_API_KEY", "")
    API_URL = "https://translation.googleapis.com/language/translate/v2"
    SOURCE_LANG = "de"   # German — change to your source language
    TARGET_LANG = "en"   # English

    # Vosk model path — set via environment variable or change default below
    # Download models from https://alphacephei.com/vosk/models
    MODEL_PATH = os.environ.get("VOSK_MODEL_PATH", "/opt/vosk-models/model")

    # Display Settings
    OLED_ROTATION = 0
    FONT_SIZE = 12
    LINE_HEIGHT = 14
    MAX_DISPLAY_LINES = 4

    # Performance Settings
    TRANSLATION_TIMEOUT = 6
    AUDIO_QUEUE_SIZE = 50
    MIN_TEXT_LENGTH = 2

    # Retry Settings
    MAX_RETRIES = 3
    RETRY_DELAY = 1

# ======== LOGGING SETUP ========
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# ======== TRANSLATION MODULE ========
class Translator:
    def __init__(self, api_key: str, api_url: str):
        self.api_key = api_key
        self.api_url = api_url
        self.session = requests.Session()
        self.cache = {}

    def translate(self, text: str, source_lang: str, target_lang: str) -> Optional[str]:
        """Translate text with caching and retry logic."""
        if not text or len(text) < Config.MIN_TEXT_LENGTH:
            return None

        cache_key = f"{source_lang}:{target_lang}:{text}"
        if cache_key in self.cache:
            logger.debug(f"Cache hit for: {text[:30]}...")
            return self.cache[cache_key]

        for attempt in range(Config.MAX_RETRIES):
            try:
                response = self.session.post(
                    self.api_url,
                    params={"key": self.api_key},
                    json={
                        "q": text,
                        "source": source_lang,
                        "target": target_lang,
                        "format": "text"
                    },
                    timeout=Config.TRANSLATION_TIMEOUT
                )
                response.raise_for_status()

                translated = response.json()["data"]["translations"][0]["translatedText"]
                self.cache[cache_key] = translated

                if len(self.cache) > 100:
                    self.cache.pop(next(iter(self.cache)))

                return translated

            except requests.exceptions.RequestException as e:
                logger.warning(f"Translation attempt {attempt + 1} failed: {e}")
                if attempt < Config.MAX_RETRIES - 1:
                    time.sleep(Config.RETRY_DELAY)
                else:
                    logger.error(f"Translation failed after {Config.MAX_RETRIES} attempts")
                    return None

    def close(self):
        """Clean up session."""
        self.session.close()

# ======== OLED DISPLAY MODULE ========
class OLEDDisplay:
    def __init__(self):
        self.device = self._init_device()
        self.font = self._load_font()
        self.last_text = ""

    def _init_device(self) -> sh1106:
        """Initialize OLED device with auto-detection."""
        for bus in [2, 1, 0]:
            for addr in [0x3C, 0x3D]:
                try:
                    serial = i2c(port=bus, address=addr)
                    device = sh1106(serial, rotate=Config.OLED_ROTATION)
                    device.cleanup = lambda: None
                    logger.info(f"OLED initialized: bus={bus}, addr=0x{addr:02X}")
                    return device
                except Exception as e:
                    logger.debug(f"Failed bus={bus}, addr=0x{addr:02X}: {e}")
        raise RuntimeError("SH1106 OLED not found. Check wiring and run 'i2cdetect -y 1'")

    def _load_font(self) -> ImageFont:
        """Load font with fallback."""
        for path in [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
        ]:
            try:
                return ImageFont.truetype(path, Config.FONT_SIZE)
            except Exception:
                continue
        logger.warning("No TrueType font found, using default")
        return ImageFont.load_default()

    def show_text(self, text: str):
        """Display text with word wrapping."""
        text = (text or "").strip()
        if not text or text == self.last_text:
            return
        self.last_text = text
        with canvas(self.device) as draw:
            lines = self._wrap_text(text, draw)
            y_offset = 0
            for line in lines[:Config.MAX_DISPLAY_LINES]:
                draw.text((1, y_offset), line, font=self.font, fill=255)
                y_offset += Config.LINE_HEIGHT

    def _wrap_text(self, text: str, draw: ImageDraw) -> list:
        """Wrap text to fit display width."""
        words = text.split()
        lines, current_line = [], ""
        max_width = self.device.width - 4
        for word in words:
            test_line = (current_line + " " + word).strip()
            if draw.textlength(test_line, font=self.font) <= max_width:
                current_line = test_line
            else:
                if current_line:
                    lines.append(current_line)
                current_line = word
        if current_line:
            lines.append(current_line)
        return lines

    def show_startup(self):
        self.show_text(f"{Config.SOURCE_LANG.upper()} → {Config.TARGET_LANG.upper()} Translator")

    def show_ready(self):
        self.show_text(f"Ready! Speak {Config.SOURCE_LANG.upper()}...")

    def clear(self):
        self.device.clear()

# ======== AUDIO HANDLER MODULE ========
class AudioHandler:
    def __init__(self):
        self.queue = deque(maxlen=Config.AUDIO_QUEUE_SIZE)
        self.samplerate = self._pick_samplerate()
        self.stream = None

    def _pick_samplerate(self) -> int:
        devices = sd.query_devices()
        if not (0 <= Config.DEVICE_INDEX < len(devices)):
            logger.error("Invalid DEVICE_INDEX. Available input devices:")
            for i, d in enumerate(devices):
                if d["max_input_channels"] > 0:
                    logger.info(f"  {i}: {d['name']} (sr={d.get('default_samplerate')})")
            raise RuntimeError("Invalid DEVICE_INDEX")
        device = devices[Config.DEVICE_INDEX]
        if device["max_input_channels"] == 0:
            raise RuntimeError(f"Device {Config.DEVICE_INDEX} has no input channels")
        try:
            sd.check_input_settings(
                device=Config.DEVICE_INDEX,
                samplerate=Config.DESIRED_SAMPLERATE,
                channels=1,
                dtype="int16"
            )
            rate = Config.DESIRED_SAMPLERATE
        except Exception:
            rate = int(device.get("default_samplerate", 48000))
            logger.warning(f"Using fallback samplerate: {rate} Hz")
        logger.info(f"Audio device: {device['name']} @ {rate} Hz")
        return rate

    def callback(self, indata, frames, time_info, status):
        if status:
            logger.warning(f"Audio status: {status}")
        self.queue.append(bytes(indata))

    def start_stream(self):
        self.stream = sd.RawInputStream(
            samplerate=self.samplerate,
            blocksize=Config.BLOCKSIZE,
            device=Config.DEVICE_INDEX,
            dtype="int16",
            channels=1,
            callback=self.callback
        )
        self.stream.start()

    def stop_stream(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()

    def get_audio(self) -> Optional[bytes]:
        return self.queue.popleft() if self.queue else None

# ======== MAIN APPLICATION ========
class VoiceTranslatorApp:
    def __init__(self):
        logger.info("Initializing Voice Translator...")
        self.display = OLEDDisplay()
        self.display.show_startup()
        self.audio = AudioHandler()
        self.translator = Translator(Config.API_KEY, Config.API_URL)
        logger.info(f"Loading Vosk model from {Config.MODEL_PATH}")
        self.model = vosk.Model(Config.MODEL_PATH)
        self.recognizer = vosk.KaldiRecognizer(self.model, self.audio.samplerate)
        self.stats = {"recognized": 0, "translated": 0, "errors": 0}

    async def process_audio(self):
        while True:
            audio_data = self.audio.get_audio()
            if audio_data:
                try:
                    if self.recognizer.AcceptWaveform(audio_data):
                        result = json.loads(self.recognizer.Result())
                        text = result.get("text", "").strip()
                        if text and len(text) >= Config.MIN_TEXT_LENGTH:
                            self.stats["recognized"] += 1
                            logger.info(f"Recognized: {text}")
                            translation = self.translator.translate(
                                text, Config.SOURCE_LANG, Config.TARGET_LANG
                            )
                            if translation:
                                self.stats["translated"] += 1
                                logger.info(f"Translation: {translation}")
                                self.display.show_text(translation)
                            else:
                                self.stats["errors"] += 1
                                self.display.show_text("Translation failed")
                    elif Config.SHOW_PARTIAL:
                        partial = json.loads(self.recognizer.PartialResult())
                        partial_text = partial.get("partial", "")
                        if partial_text:
                            print(f"\r(partial) {partial_text}", end="", flush=True)
                except Exception as e:
                    logger.error(f"Processing error: {e}")
                    self.stats["errors"] += 1
            await asyncio.sleep(0.01)

    async def run(self):
        try:
            self.display.show_ready()
            logger.info(f"Voice Translator Ready! Speak {Config.SOURCE_LANG.upper()}...")
            logger.info("Press Ctrl+C to stop")
            self.audio.start_stream()
            await self.process_audio()
        except KeyboardInterrupt:
            logger.info("\nShutting down...")
        except Exception as e:
            logger.error(f"Fatal error: {e}")
        finally:
            self.cleanup()

    def cleanup(self):
        logger.info("Cleaning up...")
        logger.info(f"Stats: Recognized={self.stats['recognized']}, "
                    f"Translated={self.stats['translated']}, "
                    f"Errors={self.stats['errors']}")
        self.audio.stop_stream()
        self.translator.close()
        self.display.show_text("Goodbye!")
        time.sleep(2)
        self.display.clear()
        logger.info("Cleanup complete")

async def main():
    app = VoiceTranslatorApp()
    await app.run()

if __name__ == "__main__":
    if platform.system() == "Emscripten":
        asyncio.ensure_future(main())
    else:
        asyncio.run(main())
