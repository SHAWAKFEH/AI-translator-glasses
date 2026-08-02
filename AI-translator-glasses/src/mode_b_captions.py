import re, time, json, os
import pvleopard
import pyaudio
import webrtcvad
import numpy as np
import threading
import queue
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

# ========= CONFIGURATION =========
ACCESS_KEY = os.environ.get("LEOPARD_ACCESS_KEY", "YOUR_LEOPARD_ACCESS_KEY")  # set via environment variable

# Audio settings - OPTIMIZED FOR SPEED
RATE = 16000
CHANNELS = 1
CHUNK_DURATION_MS = 20                 # Reduced from 30ms → 20ms for faster response
CHUNK = int(RATE * CHUNK_DURATION_MS / 1000)
SAMPLE_WIDTH = 2
MAX_SILENCE = int(0.4 * 1000 / CHUNK_DURATION_MS)  # Reduced from 0.6s → 0.4s
DEVICE_INDEX = None

# Processing settings - OPTIMIZED FOR SPEED
MIN_SEGMENT_MS = 200                   # Reduced from 250ms → 200ms (faster trigger)
MAX_SEGMENT_MS = 5000                  # Reduced from 6000ms → 5000ms (faster processing)
MAX_QUEUE_SIZE = 1                     # Reduced from 2 → 1 (immediate processing)
SAVE_TRANSCRIPTS = True
SHOW_CONFIDENCE = False                # Disabled for speed (no confidence calculation)

# Hardware settings
BUTTON_PIN = 21
LED_PIN = 18
ENABLE_HARDWARE = True

# Audio processing settings - OPTIMIZED
HIGHPASS_CUTOFF = 300  # Hz - removes low frequency noise
VAD_AGGRESSIVENESS = 2  # Reduced from 3 → 2 (faster speech detection)

# ========= LOGGING SETUP =========
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('caption_system.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ========= INIT STT =========
try:
    leopard = pvleopard.create(access_key=ACCESS_KEY)
    logger.info("Leopard STT initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize Leopard: {e}")
    raise

vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)

# ========= INIT OLED =========
def _init_oled():
    for bus in (1, 2, 0):
        for addr in (0x3C, 0x3D):
            try:
                ser = i2c(port=bus, address=addr)
                dev = sh1106(ser, rotate=0)
                dev.cleanup = lambda: None
                logger.info(f"[OLED] Found SH1106 at bus={bus}, addr=0x{addr:02X}")
                return dev
            except Exception:
                pass
    raise RuntimeError("SH1106 OLED not found. Check wiring & i2cdetect.")

device = _init_oled()

# Load font
try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
except Exception:
    FONT = ImageFont.load_default()

# ========= TRANSCRIPT MANAGER =========
class TranscriptManager:
    def __init__(self):
        self.transcripts = deque(maxlen=50)
        self.session_file = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        self.lock = threading.Lock()
        logger.info(f"Session file: {self.session_file}")
        
    def add_transcript(self, text: str, confidence: float = 1.0):
        """Add transcript with timestamp."""
        timestamp = datetime.now()
        entry = {
            "text": text,
            "confidence": confidence,
            "timestamp": timestamp
        }
        
        with self.lock:
            self.transcripts.append(entry)
            
            if SAVE_TRANSCRIPTS:
                try:
                    with open(self.session_file, 'a', encoding='utf-8') as f:
                        time_str = timestamp.strftime("%H:%M:%S")
                        # Skip confidence display for speed
                        f.write(f"[{time_str}] {text}\n")
                except Exception as e:
                    logger.error(f"Failed to save transcript: {e}")
    
    def get_stats(self):
        """Get session statistics."""
        with self.lock:
            return {
                "count": len(self.transcripts),
                "session_file": self.session_file,
                "runtime_minutes": (time.time() - start_time) / 60
            }
    
    def export_session(self):
        """Export session with formatted output."""
        export_file = f"export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        try:
            with open(export_file, 'w', encoding='utf-8') as f:
                f.write(f"Speech Caption Session Export\n")
                f.write(f"Generated: {datetime.now()}\n")
                f.write("="*50 + "\n\n")
                
                with self.lock:
                    for entry in self.transcripts:
                        time_str = entry["timestamp"].strftime("%H:%M:%S")
                        f.write(f"[{time_str}] {entry['text']}\n")
            
            logger.info(f"Session exported to: {export_file}")
            return export_file
        except Exception as e:
            logger.error(f"Export failed: {e}")
            return None

transcript_manager = TranscriptManager()
start_time = time.time()

# ========= HARDWARE CONTROLLER =========
class HardwareController:
    def __init__(self):
        self.button_pressed = False
        self.led_state = False
        self.setup_gpio()
        
    def setup_gpio(self):
        """Initialize GPIO if available."""
        if not GPIO_AVAILABLE or not ENABLE_HARDWARE:
            logger.info("Hardware controls disabled")
            return
            
        try:
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)
            
            # Button with pull-up
            GPIO.setup(BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
            GPIO.add_event_detect(BUTTON_PIN, GPIO.FALLING, 
                                callback=self._button_callback, bouncetime=300)
            
            # Status LED
            GPIO.setup(LED_PIN, GPIO.OUT)
            
            logger.info(f"Hardware initialized: Button={BUTTON_PIN}, LED={LED_PIN}")
            
        except Exception as e:
            logger.error(f"GPIO setup failed: {e}")
    
    def _button_callback(self, channel):
        """Handle button press."""
        self.button_pressed = True
        logger.info("Button pressed - showing stats")
    
    def set_led(self, state: bool):
        """Control LED."""
        if GPIO_AVAILABLE and ENABLE_HARDWARE:
            try:
                GPIO.output(LED_PIN, state)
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

# ========= ENHANCED AUDIO PROCESSING =========
def highpass_filter(samples, cutoff=HIGHPASS_CUTOFF, fs=RATE):
    """High-pass filter to improve speech clarity by removing low frequency noise."""
    rc = 1.0 / (2 * np.pi * cutoff)
    dt = 1.0 / fs
    alpha = rc / (rc + dt)
    y = np.zeros_like(samples, dtype=np.float32)
    y[0] = samples[0]
    for i in range(1, len(samples)):
        y[i] = alpha * (y[i-1] + samples[i] - samples[i-1])
    return y.astype(np.int16)

# ========= ENHANCED DISPLAY MANAGER =========
class DisplayManager:
    def __init__(self):
        self.last_text = ""
        self.lock = threading.Lock()
        self.show_stats = False
        
    def update_display(self, text: str, confidence: float = 1.0):
        """Update display with text and optional confidence."""
        text = (text or "").strip()
        if not text or (text == self.last_text and not self.show_stats):
            return
            
        with self.lock:
            try:
                if self.show_stats:
                    self._show_statistics()
                    self.show_stats = False
                else:
                    self._render_text_smart(text, confidence)
                    self.last_text = text
            except Exception as e:
                logger.error(f"Display error: {e}")
    
    def _render_text_smart(self, text: str, confidence: float = 1.0):
        """Render text with smart fitting that keeps everything on screen."""
        with canvas(device) as draw:
            # Clear display
            draw.rectangle(device.bounding_box, outline=0, fill=0)
            
            if not text:
                draw.text((2, 20), "Listening...", font=FONT, fill=255)
                return
            
            y_pos = 2
            
            # Show confidence if enabled and confidence is less than perfect
            if SHOW_CONFIDENCE and confidence < 1.0:
                conf_text = f"Confidence: {confidence:.0%}"
                draw.text((2, y_pos), conf_text, font=FONT, fill=128)
                y_pos += 14
            
            # Smart text wrapping that fits everything on screen
            lines = self._smart_wrap_text(text, max_lines=5)
            
            # Calculate starting position to center text vertically if there's space
            available_height = device.height - y_pos
            total_text_height = len(lines) * 12
            if total_text_height < available_height:
                y_pos += (available_height - total_text_height) // 2
            
            # Display lines
            line_height = 12
            for line in lines:
                draw.text((2, y_pos), line, font=FONT, fill=255)
                y_pos += line_height
    
    def _smart_wrap_text(self, text: str, max_lines: int = 5) -> list:
        """Smart text wrapping that prioritizes keeping all text visible."""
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
            text_width = temp_draw.textlength(test_line, font=FONT)
            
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
                        while (temp_draw.textlength(last_line + "...", font=FONT) > device.width - 6 
                               and len(last_line) > 10):
                            last_line = last_line[:-1]
                        lines[-1] = last_line + "..."
                    break
                
                # Start new line with current word
                current_line = word
                
                # Handle very long words that don't fit on a line
                if temp_draw.textlength(current_line, font=FONT) > device.width - 6:
                    # Break long word with hyphen
                    while (temp_draw.textlength(current_line + "-", font=FONT) > device.width - 6 
                           and len(current_line) > 5):
                        current_line = current_line[:-1]
                    current_line += "-"
                    lines.append(current_line)
                    current_line = ""
        
        # Add remaining text if we haven't exceeded max lines
        if current_line and len(lines) < max_lines:
            lines.append(current_line)
        
        return lines
    
    def _show_statistics(self):
        """Show session statistics."""
        stats = transcript_manager.get_stats()
        
        with canvas(device) as draw:
            draw.rectangle(device.bounding_box, outline=0, fill=0)
            
            draw.text((2, 2), "SESSION STATS", font=FONT, fill=255)
            draw.text((2, 16), f"Transcripts: {stats['count']}", font=FONT, fill=255)
            draw.text((2, 28), f"Runtime: {stats['runtime_minutes']:.1f}m", font=FONT, fill=255)
            draw.text((2, 40), f"File: ...{stats['session_file'][-15:]}", font=FONT, fill=255)
            draw.text((2, 52), "Press again for captions", font=FONT, fill=128)
    
    def show_stats_next(self):
        """Flag to show stats on next update."""
        self.show_stats = True

display_manager = DisplayManager()

# ========= AUDIO QUEUE =========
audio_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)

def _push_segment(b: bytes):
    """Push audio segment with overflow handling."""
    try:
        audio_queue.put_nowait(b)
    except queue.Full:
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            pass
        audio_queue.put_nowait(b)

def _seg_ms_from_bytes(b: bytes) -> float:
    return (len(b) / (RATE * SAMPLE_WIDTH)) * 1000.0

# ========= OPTIMIZED LANGUAGE FILTER =========
MIN_CHARS = 4                          # Reduced from 6 → 4 (faster acceptance)
MIN_ALPHA_RATIO = 0.4                  # Reduced from 0.5 → 0.4 (more lenient)
MIN_VOWELS = 1                         # Reduced from 2 → 1 (faster acceptance)
COMMON_WORDS = {'the', 'and', 'to', 'of', 'a', 'in', 'is', 'it', 'you', 'that', 
                'he', 'was', 'for', 'on', 'are', 'as', 'with', 'they', 'i', 'at', 
                'be', 'this', 'have', 'from', 'or', 'one', 'had', 'by', 'but', 
                'not', 'what', 'all', 'were', 'we', 'when', 'your', 'can', 'said'}

def probably_english(s: str) -> bool:
    """Optimized English detection for speed."""
    s = s.strip().lower()
    if len(s) < MIN_CHARS:
        return False
    
    # Quick letter check
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return False
    
    ratio = len(letters) / len(s)
    if ratio < MIN_ALPHA_RATIO:
        return False
    
    # Quick vowel check
    vowels = sum(1 for c in letters if c in "aeiou")
    if vowels < MIN_VOWELS:
        return False
    
    # Fast common word check - accept immediately if found
    words = s.split()
    if any(word in COMMON_WORDS for word in words):
        return True
    
    return ratio >= 0.6  # Higher threshold if no common words found

# ========= ENHANCED AUDIO CAPTURE =========
def record_vad():
    """Enhanced VAD recording with better error handling."""
    pa = pyaudio.PyAudio()
    
    try:
        # Get device info
        try:
            device_info = pa.get_default_input_device_info()
            logger.info(f"Using audio device: {device_info['name']}")
        except Exception:
            logger.warning("Could not get device info")
        
        stream = pa.open(format=pyaudio.paInt16,
                        channels=CHANNELS,
                        rate=RATE,
                        input=True,
                        input_device_index=DEVICE_INDEX,
                        frames_per_buffer=CHUNK)

        ring_buffer = deque(maxlen=5)          # Reduced from 10 → 5 (faster start)
        triggered = False
        voiced_frames = []
        silence_counter = 0

        logger.info("🎙️ FAST caption mode active. Press Ctrl+C to stop.")
        display_manager.update_display("Ready...")
        hardware.set_led(True)
        time.sleep(0.3)                        # Reduced from 0.5s → 0.3s
        hardware.set_led(False)

        while True:
            try:
                frame = stream.read(CHUNK, exception_on_overflow=False)
                is_speech = vad.is_speech(frame, RATE)

                # Check for button press
                if hardware.button_pressed:
                    hardware.button_pressed = False
                    display_manager.show_stats_next()

                if not triggered:
                    ring_buffer.append(frame)
                    if is_speech:
                        triggered = True
                        voiced_frames.extend(ring_buffer)
                        ring_buffer.clear()
                        hardware.set_led(True)  # Indicate recording
                else:
                    voiced_frames.append(frame)
                    if is_speech:
                        silence_counter = 0
                    else:
                        silence_counter += 1
                        if silence_counter > MAX_SILENCE:
                            hardware.set_led(False)  # Stop recording indicator
                            
                            audio_data = b"".join(voiced_frames)
                            seg_ms = _seg_ms_from_bytes(audio_data)
                            
                            if MIN_SEGMENT_MS <= seg_ms <= MAX_SEGMENT_MS:
                                _push_segment(audio_data)
                                logger.debug(f"Queued segment: {seg_ms:.0f}ms")
                            
                            # Reset
                            triggered = False
                            voiced_frames = []
                            silence_counter = 0
                            
            except Exception as e:
                logger.error(f"Audio processing error: {e}")
                time.sleep(0.1)
                
    except KeyboardInterrupt:
        logger.info("Stopping capture...")
        _push_segment(None)
        display_manager.update_display("Exporting session...")
        
        # Export session on exit
        export_file = transcript_manager.export_session()
        if export_file:
            display_manager.update_display(f"Saved: {export_file}")
            time.sleep(2)
        
    except Exception as e:
        logger.error(f"Audio system error: {e}")
        _push_segment(None)
        
    finally:
        try:
            stream.stop_stream()
            stream.close()
            pa.terminate()
            hardware.cleanup()
            logger.info("System cleaned up")
        except Exception as e:
            logger.error(f"Cleanup error: {e}")

# ========= ENHANCED TRANSCRIPTION WORKER =========
def enhanced_transcribe_worker():
    """Enhanced transcription with confidence tracking."""
    logger.info("Enhanced transcription worker started")
    
    while True:
        try:
            audio = audio_queue.get()
            if audio is None:
                break
                
            samples = np.frombuffer(audio, dtype=np.int16)
            
            # Apply high-pass filter for better speech clarity
            filtered_samples = highpass_filter(samples)
            
            # Fast transcription processing
            transcript, words = leopard.process(filtered_samples)
            
            text = (transcript or "").strip()
            
            # Skip confidence calculation for speed
            if text and probably_english(text):
                logger.info(f"🗣️ [FAST] {text}")
                
                # Add to transcript manager (simplified)
                transcript_manager.add_transcript(text, 1.0)
                
                # Update display immediately
                display_manager.update_display(text, 1.0)
                
                # Quick LED feedback
                hardware.set_led(True)
                time.sleep(0.05)                   # Reduced from 0.1s → 0.05s
                hardware.set_led(False)
            else:
                logger.debug(f"Filtered: '{text}'")
                
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            continue

# ========= MAIN =========
if __name__ == "__main__":
    try:
        # Check access key
        if ACCESS_KEY == "YOUR_LEOPARD_ACCESS_KEY":
            logger.error("Please set your Leopard access key!")
            exit(1)
        
        # Start transcription worker
        threading.Thread(target=enhanced_transcribe_worker, daemon=True).start()
        
        # Show startup info
        display_manager.update_display("Initializing...")
        time.sleep(1)
        
        # Start main recording
        record_vad()
        
    except Exception as e:
        logger.error(f"System error: {e}")
        display_manager.update_display(f"Error: {str(e)[:30]}")
    finally:
        hardware.cleanup()
        logger.info("Application shutdown complete")


























