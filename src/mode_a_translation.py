#!/usr/bin/env python3
"""
Mode A: English speech -> translated into a selected target language.
"""

import pvleopard, pyaudio, webrtcvad, numpy as np
import threading, queue, requests, time, hashlib, json, os
from collections import deque
from datetime import datetime
import logging

# GPIO for hardware controls (if available)
try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    GPIO_AVAILABLE = False

# ---- OLED (SH1106) ----
from luma.core.interface.serial import i2c
from luma.oled.device import sh1106
from luma.core.render import canvas
from PIL import ImageFont, ImageDraw, Image

# ========= ENHANCED CONFIGURATION =========
class TranslationConfig:
    def __init__(self):
        self.config_file = "translation_config.json"
        self.load_config()
        
    def load_config(self):
        """Load configuration from file or use defaults."""
        defaults = {
            "keys": {
                "leopard_access_key": os.environ.get("LEOPARD_ACCESS_KEY", ""),
                "google_api_key": os.environ.get("GOOGLE_API_KEY", "")
            },
            "translation": {
                "source_lang": "en",
                "target_lang": "es",
                "api_url": "https://translation.googleapis.com/language/translate/v2",
                "timeout_seconds": 4,
                "cache_duration_hours": 1,
                "min_words_to_translate": 3,
                "show_original_text": True
            },
            "audio": {
                "rate": 16000,
                "chunk_duration_ms": 20,
                "max_silence_ms": 400,
                "device_index": None,
                "highpass_cutoff": 300,
                "vad_aggressiveness": 2
            },
            "display": {
                "font_size": 12,
                "show_language_indicator": True,
                "alternate_display_seconds": 3,
                "scroll_speed": 0.5
            },
            "processing": {
                "min_segment_ms": 250,
                "max_segment_ms": 6000,
                "save_translations": True,
                "max_history": 100
            },
            "hardware": {
                "button_pin": 21,
                "led_pin": 18,
                "enable_controls": True
            }
        }
        
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    user_config = json.load(f)
                    self._merge_config(defaults, user_config)
            except Exception as e:
                print(f"Config load error: {e}, using defaults")
        
        self.__dict__.update(defaults)
    
    def _merge_config(self, defaults, user_config):
        """Recursively merge user config with defaults."""
        for key, value in user_config.items():
            if key in defaults:
                if isinstance(value, dict) and isinstance(defaults[key], dict):
                    self._merge_config(defaults[key], value)
                else:
                    defaults[key] = value
    
    def save_config(self):
        """Save current configuration."""
        config_data = {k: v for k, v in self.__dict__.items() if k != 'config_file'}
        try:
            with open(self.config_file, 'w') as f:
                json.dump(config_data, f, indent=2)
        except Exception as e:
            print(f"Config save error: {e}")

config = TranslationConfig()

# ========= LOGGING SETUP =========
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('translation_system.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ========= AUDIO CONSTANTS =========
RATE = config.audio["rate"]
CHANNELS = 1
CHUNK_DURATION_MS = config.audio["chunk_duration_ms"]
CHUNK = int(RATE * CHUNK_DURATION_MS / 1000)
SAMPLE_WIDTH = 2
MAX_SILENCE = int(config.audio["max_silence_ms"] / CHUNK_DURATION_MS)
DEVICE_INDEX = config.audio["device_index"]

# ========= INIT STT =========
try:
    leopard = pvleopard.create(access_key=config.keys["leopard_access_key"])
    logger.info("Leopard STT initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize Leopard: {e}")
    raise

vad = webrtcvad.Vad(config.audio["vad_aggressiveness"])

# ========= ENHANCED TRANSLATION MANAGER =========
class TranslationManager:
    def __init__(self):
        self.session = requests.Session()
        self.cache = {}
        self.translations = deque(maxlen=config.processing["max_history"])
        self.session_file = f"translations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        self.lock = threading.Lock()
        self.stats = {
            "translations_count": 0,
            "cache_hits": 0,
            "api_calls": 0,
            "errors": 0
        }
        logger.info(f"Translation session file: {self.session_file}")
    
    def _cache_key(self, text, src, tgt):
        """Generate cache key for translation."""
        return hashlib.sha1(f"{src}|{tgt}|{text}".encode()).hexdigest()
    
    def translate(self, text: str) -> str:
        """Translate text with caching and error handling."""
        if not text.strip():
            return ""
        
        src = config.translation["source_lang"]
        tgt = config.translation["target_lang"]
        cache_key = self._cache_key(text, src, tgt)
        
        # Check cache first
        cached = self.cache.get(cache_key)
        if cached:
            cache_time, translation = cached
            cache_age_hours = (time.time() - cache_time) / 3600
            if cache_age_hours < config.translation["cache_duration_hours"]:
                self.stats["cache_hits"] += 1
                logger.debug(f"Cache hit: {text[:30]}...")
                return translation
        
        # Make API call
        try:
            self.stats["api_calls"] += 1
            response = self.session.post(
                config.translation["api_url"],
                params={"key": config.keys["google_api_key"]},
                json={
                    "q": text,
                    "source": src,
                    "target": tgt,
                    "format": "text"
                },
                timeout=config.translation["timeout_seconds"]
            )
            response.raise_for_status()
            
            result = response.json()["data"]["translations"][0]["translatedText"]
            
            # Cache the result
            self.cache[cache_key] = (time.time(), result)
            
            # Save to session if enabled
            if config.processing["save_translations"]:
                self._save_translation(text, result)
            
            self.stats["translations_count"] += 1
            logger.debug(f"Translated: {text[:30]}... → {result[:30]}...")
            return result
            
        except requests.RequestException as e:
            self.stats["errors"] += 1
            logger.error(f"Translation API error: {e}")
            return ""
        except Exception as e:
            self.stats["errors"] += 1
            logger.error(f"Translation error: {e}")
            return ""
    
    def _save_translation(self, original: str, translated: str):
        """Save translation pair to session file."""
        try:
            timestamp = datetime.now().strftime("%H:%M:%S")
            src_lang = config.translation["source_lang"].upper()
            tgt_lang = config.translation["target_lang"].upper()
            
            with open(self.session_file, 'a', encoding='utf-8') as f:
                f.write(f"[{timestamp}] {src_lang}: {original}\n")
                f.write(f"[{timestamp}] {tgt_lang}: {translated}\n\n")
                
        except Exception as e:
            logger.error(f"Failed to save translation: {e}")
    
    def add_translation_pair(self, original: str, translated: str):
        """Add translation pair to history."""
        with self.lock:
            entry = {
                "original": original,
                "translated": translated,
                "timestamp": datetime.now(),
                "source_lang": config.translation["source_lang"],
                "target_lang": config.translation["target_lang"]
            }
            self.translations.append(entry)
    
    def get_stats(self):
        """Get translation statistics."""
        cache_hit_rate = (self.stats["cache_hits"] / max(1, self.stats["api_calls"] + self.stats["cache_hits"])) * 100
        return {
            **self.stats,
            "cache_hit_rate": cache_hit_rate,
            "cache_size": len(self.cache),
            "history_size": len(self.translations)
        }
    
    def export_session(self):
        """Export translation session."""
        export_file = f"export_translations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        try:
            with open(export_file, 'w', encoding='utf-8') as f:
                f.write(f"Translation Session Export\n")
                f.write(f"Generated: {datetime.now()}\n")
                f.write(f"Language Pair: {config.translation['source_lang'].upper()} → {config.translation['target_lang'].upper()}\n")
                f.write("="*60 + "\n\n")
                
                stats = self.get_stats()
                f.write(f"Session Statistics:\n")
                f.write(f"- Total Translations: {stats['translations_count']}\n")
                f.write(f"- API Calls: {stats['api_calls']}\n")
                f.write(f"- Cache Hit Rate: {stats['cache_hit_rate']:.1f}%\n")
                f.write(f"- Errors: {stats['errors']}\n\n")
                
                with self.lock:
                    for entry in self.translations:
                        time_str = entry["timestamp"].strftime("%H:%M:%S")
                        f.write(f"[{time_str}] {entry['source_lang'].upper()}: {entry['original']}\n")
                        f.write(f"[{time_str}] {entry['target_lang'].upper()}: {entry['translated']}\n\n")
            
            logger.info(f"Session exported to: {export_file}")
            return export_file
        except Exception as e:
            logger.error(f"Export failed: {e}")
            return None

translation_manager = TranslationManager()

# ========= HARDWARE CONTROLLER =========
class HardwareController:
    def __init__(self):
        self.button_pressed = False
        self.led_state = False
        self.setup_gpio()
        
    def setup_gpio(self):
        """Initialize GPIO if available."""
        if not GPIO_AVAILABLE or not config.hardware["enable_controls"]:
            logger.info("Hardware controls disabled")
            return
            
        try:
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)
            
            button_pin = config.hardware["button_pin"]
            led_pin = config.hardware["led_pin"]
            
            GPIO.setup(button_pin, GPIO.IN, pull_up_down=GPIO.PUD_UP)
            GPIO.add_event_detect(button_pin, GPIO.FALLING, 
                                callback=self._button_callback, bouncetime=300)
            
            GPIO.setup(led_pin, GPIO.OUT)
            
            logger.info(f"Hardware initialized: Button={button_pin}, LED={led_pin}")
            
        except Exception as e:
            logger.error(f"GPIO setup failed: {e}")
    
    def _button_callback(self, channel):
        """Handle button press."""
        self.button_pressed = True
        logger.info("Button pressed - toggling display mode")
    
    def set_led(self, state: bool):
        """Control LED."""
        if GPIO_AVAILABLE and config.hardware["enable_controls"]:
            try:
                GPIO.output(config.hardware["led_pin"], state)
                self.led_state = state
            except Exception:
                pass
    
    def cleanup(self):
        """Clean up GPIO."""
        if GPIO_AVAILABLE:
            try:
                GPIO.cleanup()
            except Exception:
                pass

hardware = HardwareController()

# ========= ENHANCED DISPLAY MANAGER =========
class TranslationDisplayManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.current_mode = "translation"  # translation, original, stats
        self.last_original = ""
        self.last_translation = ""
        self.last_update = time.time()
        self.font = self._load_font()
        
    def _load_font(self):
        """Load font with size from config."""
        font_paths = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
        ]
        
        for font_path in font_paths:
            try:
                return ImageFont.truetype(font_path, config.display["font_size"])
            except Exception:
                continue
        return ImageFont.load_default()
    
    def update_translation(self, original: str, translated: str):
        """Update display with Spanish translation only."""
        with self.lock:
            self.last_original = original
            self.last_translation = translated
            self.last_update = time.time()
            
            if self.current_mode == "translation":
                self._render_spanish_only(translated)
            elif self.current_mode == "original":
                self._render_original(original)
    
    def _render_spanish_only(self, translated: str):
        """Render only Spanish translation with smart text fitting."""
        try:
            with canvas(device) as draw:
                draw.rectangle(device.bounding_box, outline=0, fill=0)
                
                if not translated:
                    draw.text((2, 20), "Escuchando...", font=self.font, fill=255)
                    return
                
                # Smart text wrapping that fits the screen
                lines = self._smart_wrap_text(translated, max_lines=5)
                
                # Calculate starting position to center text vertically
                total_height = len(lines) * 12
                start_y = max(2, (device.height - total_height) // 2)
                
                # Draw the Spanish text
                y_pos = start_y
                for line in lines:
                    draw.text((2, y_pos), line, font=self.font, fill=255)
                    y_pos += 12
                    
        except Exception as e:
            logger.error(f"Spanish display error: {e}")
    
    def _smart_wrap_text(self, text: str, max_lines: int = 5) -> list:
        """Smart text wrapping that prioritizes keeping text on screen."""
        if not text:
            return []
        
        # Create a temporary canvas for accurate text measurement
        temp_image = Image.new('1', (device.width, device.height))
        temp_draw = ImageDraw.Draw(temp_image)
        
        words = text.split()
        lines = []
        current_line = ""
        
        for word in words:
            test_line = f"{current_line} {word}".strip()
            text_width = temp_draw.textlength(test_line, font=self.font)
            
            if text_width <= device.width - 6:  # 3px margin each side
                current_line = test_line
            else:
                # Current line is full, start new line
                if current_line:
                    lines.append(current_line)
                
                # Check if we've reached max lines
                if len(lines) >= max_lines:
                    # Truncate last line with ellipsis if needed
                    if len(lines) == max_lines:
                        last_line = lines[-1]
                        while (temp_draw.textlength(last_line + "...", font=self.font) > device.width - 6 
                               and len(last_line) > 10):
                            last_line = last_line[:-1]
                        lines[-1] = last_line + "..."
                    break
                
                # Start new line with current word
                current_line = word
                
                # Handle very long words that don't fit on a line
                if temp_draw.textlength(current_line, font=self.font) > device.width - 6:
                    # Break long word with hyphen
                    while (temp_draw.textlength(current_line + "-", font=self.font) > device.width - 6 
                           and len(current_line) > 5):
                        current_line = current_line[:-1]
                    current_line += "-"
                    lines.append(current_line)
                    current_line = ""
        
        # Add remaining text if we haven't exceeded max lines
        if current_line and len(lines) < max_lines:
            lines.append(current_line)
        
        return lines
    
    def _render_original(self, original: str):
        """Render original text only."""
        try:
            with canvas(device) as draw:
                draw.rectangle(device.bounding_box, outline=0, fill=0)
                
                # Language indicator
                lang_indicator = f"{config.translation['source_lang'].upper()}: ORIGINAL"
                draw.text((2, 2), lang_indicator, font=self.font, fill=255)
                
                # Original text
                lines = self._wrap_text(original)
                y_pos = 16
                line_height = 12
                
                for line in lines[:4]:
                    draw.text((2, y_pos), line, font=self.font, fill=255)
                    y_pos += line_height
                    
        except Exception as e:
            logger.error(f"Original display error: {e}")
    
    def _wrap_text(self, text: str) -> list:
        """Basic word wrap for original text mode."""
        words = text.split()
        lines = []
        current_line = ""
        
        # Create a temporary canvas for text measurement  
        temp_image = Image.new('1', (device.width, device.height))
        temp_draw = ImageDraw.Draw(temp_image)
        
        for word in words:
            test_line = f"{current_line} {word}".strip()
            if temp_draw.textlength(test_line, font=self.font) <= device.width - 4:
                current_line = test_line
            else:
                if current_line:
                    lines.append(current_line)
                current_line = word
        
        if current_line:
            lines.append(current_line)
        
        return lines
    
    def show_statistics(self):
        """Display translation statistics."""
        with self.lock:
            try:
                stats = translation_manager.get_stats()
                
                with canvas(device) as draw:
                    draw.rectangle(device.bounding_box, outline=0, fill=0)
                    
                    draw.text((2, 2), "TRANSLATION STATS", font=self.font, fill=255)
                    draw.line((0, 14, device.width, 14), fill=255)
                    
                    draw.text((2, 18), f"Translations: {stats['translations_count']}", font=self.font, fill=255)
                    draw.text((2, 30), f"Cache hits: {stats['cache_hit_rate']:.1f}%", font=self.font, fill=255)
                    draw.text((2, 42), f"API calls: {stats['api_calls']}", font=self.font, fill=255)
                    draw.text((2, 54), f"Errors: {stats['errors']}", font=self.font, fill=255)
                    
            except Exception as e:
                logger.error(f"Stats display error: {e}")
    
    def toggle_mode(self):
        """Toggle between display modes."""
        modes = ["translation", "original", "stats"]
        current_idx = modes.index(self.current_mode)
        self.current_mode = modes[(current_idx + 1) % len(modes)]
        
        if self.current_mode == "stats":
            self.show_statistics()
        elif self.current_mode == "original" and self.last_original:
            self._render_original(self.last_original)
        elif self.current_mode == "translation" and self.last_translation:
            self._render_translation(self.last_translation, self.last_original)

display_manager = TranslationDisplayManager()

# ========= INIT OLED =========
def _init_oled():
    for bus in (1, 2, 0):
        for addr in (0x3C, 0x3D):
            try:
                ser = i2c(port=bus, address=addr)
                dev = sh1106(ser, rotate=0)
                dev.cleanup = lambda: None
                logger.info(f"OLED initialized: bus={bus}, addr=0x{addr:02X}")
                return dev
            except Exception:
                pass
    raise RuntimeError("SH1106 OLED not found. Check wiring.")

device = _init_oled()

# ========= ENHANCED AUDIO PROCESSING =========
def highpass_filter(samples, cutoff=None, fs=RATE):
    """Enhanced high-pass filter with configurable cutoff."""
    if cutoff is None:
        cutoff = config.audio["highpass_cutoff"]
    
    rc = 1.0 / (2 * np.pi * cutoff)
    dt = 1.0 / fs
    alpha = rc / (rc + dt)
    y = np.zeros_like(samples, dtype=np.float32)
    y[0] = samples[0]
    for i in range(1, len(samples)):
        y[i] = alpha * (y[i-1] + samples[i] - samples[i-1])
    return y.astype(np.int16)

# ========= QUEUES =========
audio_queue = queue.Queue(maxsize=1)
trans_queue = queue.Queue(maxsize=1)

def _push_latest(q: queue.Queue, item):
    """Push item to queue, dropping oldest if full."""
    try:
        q.put_nowait(item)
    except queue.Full:
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        q.put_nowait(item)

def _seg_ms(b: bytes) -> float:
    """Calculate segment duration in milliseconds."""
    return (len(b) / (RATE * SAMPLE_WIDTH)) * 1000.0

# ========= ENHANCED PRODUCERS/CONSUMERS =========
def record_vad():
    """Enhanced VAD recording with hardware integration."""
    pa = pyaudio.PyAudio()
    
    try:
        # Get device info
        try:
            device_info = pa.get_default_input_device_info()
            logger.info(f"Using audio device: {device_info['name']}")
        except Exception:
            logger.warning("Could not get device info")
        
        stream = pa.open(
            format=pyaudio.paInt16,
            channels=CHANNELS,
            rate=RATE,
            input=True,
            input_device_index=DEVICE_INDEX,
            frames_per_buffer=CHUNK
        )

        ring_buffer = deque(maxlen=5)
        triggered = False
        voiced_frames, silence_counter = [], 0

        src_lang = config.translation["source_lang"].upper()
        tgt_lang = config.translation["target_lang"].upper()
        logger.info(f"🎙️ Real-time translation: {src_lang} → {tgt_lang}")
        
        display_manager.update_translation("", "Escuchando...")
        hardware.set_led(True)
        time.sleep(0.5)
        hardware.set_led(False)

        while True:
            try:
                frame = stream.read(CHUNK, exception_on_overflow=False)
                speech = vad.is_speech(frame, RATE)

                # Check for button press
                if hardware.button_pressed:
                    hardware.button_pressed = False
                    display_manager.toggle_mode()

                if not triggered:
                    ring_buffer.append(frame)
                    if speech:
                        triggered = True
                        voiced_frames.extend(ring_buffer)
                        ring_buffer.clear()
                        hardware.set_led(True)  # Recording indicator
                else:
                    voiced_frames.append(frame)
                    if speech:
                        silence_counter = 0
                    else:
                        silence_counter += 1
                        if silence_counter > MAX_SILENCE:
                            hardware.set_led(False)  # Stop recording
                            
                            audio_data = b"".join(voiced_frames)
                            dur = _seg_ms(audio_data)
                            
                            if config.processing["min_segment_ms"] <= dur <= config.processing["max_segment_ms"]:
                                _push_latest(audio_queue, audio_data)
                                logger.debug(f"Queued audio: {dur:.0f}ms")
                            
                            triggered = False
                            voiced_frames = []
                            silence_counter = 0
                            
            except Exception as e:
                logger.error(f"Audio processing error: {e}")
                time.sleep(0.1)
                
    except KeyboardInterrupt:
        logger.info("Stopping translation system...")
        _push_latest(audio_queue, None)
        _push_latest(trans_queue, None)
        
        # Export session
        display_manager.update_translation("", "Exportando...")
        export_file = translation_manager.export_session()
        if export_file:
            display_manager.update_translation("", f"Guardado: {export_file}")
            time.sleep(2)
        
    except Exception as e:
        logger.error(f"Audio system error: {e}")
        _push_latest(audio_queue, None)
        _push_latest(trans_queue, None)
        
    finally:
        try:
            stream.stop_stream()
            stream.close()
            pa.terminate()
            hardware.cleanup()
            logger.info("Audio system cleaned up")
        except Exception as e:
            logger.error(f"Cleanup error: {e}")

def asr_worker():
    """Enhanced ASR worker with better filtering."""
    logger.info("ASR worker started")
    
    while True:
        try:
            audio = audio_queue.get()
            if audio is None:
                break
                
            # Apply high-pass filter
            samples = highpass_filter(np.frombuffer(audio, dtype=np.int16))
            
            start_time = time.time()
            transcript, _ = leopard.process(samples)
            process_time = time.time() - start_time
            
            text = (transcript or "").strip()
            if not text:
                continue
                
            logger.info(f"🗣️ [{process_time:.2f}s] {text}")
            
            # Check minimum word count for translation
            word_count = len(text.split())
            if word_count >= config.translation["min_words_to_translate"]:
                _push_latest(trans_queue, text)
            else:
                logger.debug(f"Skipping translation: only {word_count} words")
                
        except Exception as e:
            logger.error(f"ASR error: {e}")
            continue

def translate_worker():
    """Enhanced translation worker with display integration."""
    logger.info("Translation worker started")
    
    while True:
        try:
            text = trans_queue.get()
            if text is None:
                break
                
            start_time = time.time()
            translated = translation_manager.translate(text)
            translate_time = time.time() - start_time
            
            if translated:
                logger.info(f"🌐 [{translate_time:.2f}s] {config.translation['target_lang'].upper()}: {translated}")
                
                # Add to translation history
                translation_manager.add_translation_pair(text, translated)
                
                # Update display
                display_manager.update_translation(text, translated)
                
                # LED feedback
                hardware.set_led(True)
                time.sleep(0.1)
                hardware.set_led(False)
            else:
                logger.warning(f"Translation failed for: {text[:50]}...")
                
        except Exception as e:
            logger.error(f"Translation worker error: {e}")
            continue

# ========= MAIN =========
if __name__ == "__main__":
    try:
        # Validate configuration
        if not config.keys["leopard_access_key"] or not config.keys["google_api_key"]:
            logger.error("Please set Leopard and Google API keys in config!")
            exit(1)
        
        # Start worker threads
        threading.Thread(target=asr_worker, daemon=True).start()
        threading.Thread(target=translate_worker, daemon=True).start()
        
        # Show startup info
        src_lang = config.translation["source_lang"].upper()
        tgt_lang = config.translation["target_lang"].upper()
        display_manager.update_translation("", f"Inicializando {src_lang}→{tgt_lang}...")
        time.sleep(1)
        
        # Start main recording
        record_vad()
        
    except Exception as e:
        logger.error(f"System error: {e}")
        try:
            display_manager.update_translation("", f"Error: {str(e)[:20]}")
        except:
            pass
    finally:
        hardware.cleanup()
        config.save_config()
        logger.info("Translation system shutdown complete")










