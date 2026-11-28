#!/usr/bin/env python3
"""
Taxadvisor AI - Sri Lankan tax voice assistant (Alexa-style) for Raspberry Pi.

Flow:  mic -> voice detection -> OpenAI speech-to-text -> wake word check
       -> OpenAI chat (streamed) -> sentence-by-sentence text-to-speech -> speaker

Languages: English, Sinhala, Tamil.  Topic: Sri Lankan tax only (enforced by prompt.txt).
"""
import argparse
import io
import os
import queue
import re
import sys
import threading
import time
import wave
from pathlib import Path

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
import sounddevice as sd
from dotenv import load_dotenv
from gtts import gTTS
from openai import OpenAI
from pygame import mixer

BASE = Path(__file__).parent
load_dotenv(BASE / ".env")

# ---------------------------------------------------------------- settings
API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
STT_MODEL = os.getenv("STT_MODEL", "gpt-4o-mini-transcribe")
TTS_MODEL = os.getenv("TTS_MODEL", "gpt-4o-mini-tts")
TTS_VOICE = os.getenv("TTS_VOICE", "alloy")
FOLLOWUP_SECONDS = float(os.getenv("FOLLOWUP_SECONDS", "8"))
MIN_THRESHOLD = float(os.getenv("MIN_THRESHOLD", "500"))
SILENCE_SECONDS = float(os.getenv("SILENCE_SECONDS", "1.0"))
INPUT_DEVICE = os.getenv("INPUT_DEVICE")
INPUT_DEVICE = int(INPUT_DEVICE) if INPUT_DEVICE not in (None, "") else None
WAKE_WORDS = [w.strip().lower() for w in os.getenv(
    "WAKE_WORDS", "hey tax advisor,tax advisor,taxadvisor,tax adviser").split(",") if w.strip()]
MAX_HISTORY_TURNS = 8

RATE = 16000
BLOCK = 480                      # 30 ms
MAX_UTTERANCE_SECONDS = 15
MIN_UTTERANCE_SECONDS = 0.4

STOP_WORDS = ["stop", "cancel", "goodbye", "good bye", "that's all", "thank you", "thanks",
              "නවත්වන්න", "ස්තූතියි", "ස්තුතියි", "நிறுத்து", "நன்றி"]

SYSTEM_PROMPT = (BASE / "prompt.txt").read_text(encoding="utf-8")

GREETING = {
    "en": "Yes, how can I help with Sri Lankan tax?",
}
ERROR_MSG = "Sorry, I am having trouble right now. Please try again."
OTHER_LANG_MSG = "Please speak to me in English, Sinhala or Tamil."

client = None
history = []                     # [{"role":..., "content":...}]


# ---------------------------------------------------------------- audio out
def init_audio():
    mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=2048)
    mixer.init()


def make_beep(freq=880, ms=120):
    t = np.linspace(0, ms / 1000, int(44100 * ms / 1000), endpoint=False)
    wave_ = (np.sin(2 * np.pi * freq * t) * 0.35 * 32767).astype(np.int16)
    return mixer.Sound(buffer=np.column_stack([wave_, wave_]).tobytes())


def play_mp3(data: bytes):
    mixer.music.load(io.BytesIO(data), "mp3")
    mixer.music.play()
    while mixer.music.get_busy():
        time.sleep(0.03)
    mixer.music.unload()


def detect_lang(text: str) -> str:
    """Pick the TTS language from the script of the text."""
    si = sum(1 for c in text if "඀" <= c <= "෿")
    ta = sum(1 for c in text if "஀" <= c <= "௿")
    if si > ta and si > 2:
        return "si"
    if ta > si and ta > 2:
        return "ta"
    return "en"


def synthesize(text: str) -> bytes:
    """English -> OpenAI voice. Sinhala/Tamil -> Google TTS (clearer for these languages)."""
    lang = detect_lang(text)
    if lang == "en":
        try:
            return client.audio.speech.create(
                model=TTS_MODEL, voice=TTS_VOICE, input=text, response_format="mp3").content
        except Exception as e:
            print(f"[tts] OpenAI TTS failed ({e}), falling back to gTTS")
    buf = io.BytesIO()
    gTTS(text=text, lang=lang).write_to_fp(buf)
    return buf.getvalue()


class Speaker:
    """Synthesizes and plays sentences in the background so speech starts quickly."""

    def __init__(self):
        self.text_q = queue.Queue()
        self.audio_q = queue.Queue(maxsize=3)
        threading.Thread(target=self._synth_loop, daemon=True).start()
        threading.Thread(target=self._play_loop, daemon=True).start()

    def say(self, text):
        text = text.strip()
        if text:
            self.text_q.put(text)

    def wait(self):
        self.text_q.join()
        self.audio_q.join()

    def _synth_loop(self):
        while True:
            text = self.text_q.get()
            try:
                self.audio_q.put(synthesize(text))
            except Exception as e:
                print(f"[tts] failed: {e}")
            finally:
                self.text_q.task_done()

    def _play_loop(self):
        while True:
            data = self.audio_q.get()
            try:
                play_mp3(data)
            except Exception as e:
                print(f"[audio] playback failed: {e}")
            finally:
                self.audio_q.task_done()


# ---------------------------------------------------------------- audio in
def listen(timeout=None, threshold=None):
    """Record one utterance. Returns int16 numpy array, or None on timeout."""
    threshold = threshold or MIN_THRESHOLD
    pre = []                      # rolling pre-roll so first syllable is not cut
    frames = []
    speaking = False
    loud_run = 0
    silent_blocks = 0
    start = time.time()
    silence_limit = int(SILENCE_SECONDS * RATE / BLOCK)

    with sd.InputStream(samplerate=RATE, channels=1, dtype="int16",
                        blocksize=BLOCK, device=INPUT_DEVICE) as stream:
        while True:
            block, _ = stream.read(BLOCK)
            block = block[:, 0]
            level = float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))

            if not speaking:
                pre.append(block)
                pre = pre[-10:]
                loud_run = loud_run + 1 if level > threshold else 0
                if loud_run >= 3:
                    speaking = True
                    frames = list(pre)
                    speech_start = time.time()
                elif timeout and time.time() - start > timeout:
                    return None
            else:
                frames.append(block)
                silent_blocks = silent_blocks + 1 if level < threshold * 0.7 else 0
                if silent_blocks >= silence_limit:
                    break
                if time.time() - speech_start > MAX_UTTERANCE_SECONDS:
                    break

    audio = np.concatenate(frames)
    if len(audio) / RATE < MIN_UTTERANCE_SECONDS:
        return None if timeout else np.array([], dtype=np.int16)
    return audio


def calibrate():
    """Measure room noise so the threshold adapts to the environment."""
    with sd.InputStream(samplerate=RATE, channels=1, dtype="int16",
                        blocksize=BLOCK, device=INPUT_DEVICE) as stream:
        levels = []
        for _ in range(int(1.0 * RATE / BLOCK)):
            b, _ = stream.read(BLOCK)
            levels.append(float(np.sqrt(np.mean(b.astype(np.float32) ** 2))))
    noise = float(np.mean(levels))
    thr = max(MIN_THRESHOLD, noise * 3)
    print(f"[mic] noise floor {noise:.0f}, threshold {thr:.0f}")
    return thr


def transcribe(audio: np.ndarray) -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(audio.tobytes())
    buf.seek(0)
    buf.name = "speech.wav"
    r = client.audio.transcriptions.create(
        model=STT_MODEL, file=buf,
        prompt="Sri Lankan tax question. Hey Tax Advisor. PAYE, APIT, VAT, SSCL, TIN, "
               "ටැක්ස්, බදු, வரி. English, Sinhala or Tamil.")
    return r.text.strip()


# ---------------------------------------------------------------- brain
def strip_wake(text: str):
    """Return (heard_wake_word, remaining_text)."""
    low = text.lower()
    for w in sorted(WAKE_WORDS, key=len, reverse=True):
        i = low.find(w)
        if i != -1:
            rest = (text[:i] + " " + text[i + len(w):]).strip(" ,.!?-")
            return True, rest
    return False, text


def is_stop(text: str) -> bool:
    low = re.sub(r"[^\w\s']", "", text.lower()).strip()
    return any(low == s or low.startswith(s + " ") for s in STOP_WORDS) and len(low.split()) <= 4


def hallucination(text: str) -> bool:
    """Whisper-style models invent text on near-silence; ignore those."""
    low = text.lower().strip(" .!")
    return len(low) < 3 or low in {"you", "thank you", "thanks for watching", "bye"}


SENTENCE_END = re.compile(r"(?<=[.!?।])\s+|\n+")


def answer(question: str, speaker: Speaker):
    """Stream the model reply, handing each finished sentence to the speaker."""
    global history
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history + \
               [{"role": "user", "content": question}]
    full, buf = "", ""
    stream = client.chat.completions.create(
        model=CHAT_MODEL, messages=messages, stream=True,
        temperature=0.4, max_tokens=500)
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content or ""
        full += delta
        buf += delta.replace("*", "").replace("#", "")
        parts = SENTENCE_END.split(buf)
        for s in parts[:-1]:
            print(s)
            speaker.say(s)
        buf = parts[-1]
    if buf.strip():
        print(buf)
        speaker.say(buf)
    history += [{"role": "user", "content": question},
                {"role": "assistant", "content": full}]
    history = history[-MAX_HISTORY_TURNS * 2:]


# ---------------------------------------------------------------- main loop
def main():
    global client
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", action="store_true", help="list audio devices and exit")
    ap.add_argument("--test-speaker", action="store_true", help="play a test phrase and exit")
    args = ap.parse_args()

    if args.devices:
        print(sd.query_devices())
        return

    if len(API_KEY) < 20:
        sys.exit("OPENAI_API_KEY missing. Copy .env.example to .env and add your key.")
    client = OpenAI(api_key=API_KEY, timeout=30, max_retries=2)

    init_audio()
    speaker = Speaker()

    if args.test_speaker:
        for t in ["Hello, this is Taxadvisor AI.", "ආයුබෝවන්, මම ටැක්ස් ඇඩ්වයිසර්.",
                  "வணக்கம், நான் டாக்ஸ் அட்வைசர்."]:
            speaker.say(t)
        speaker.wait()
        return

    beep_on, beep_off = make_beep(880), make_beep(520)
    threshold = calibrate()
    speaker.say("Taxadvisor AI is ready. Say, Hey Tax Advisor.")
    speaker.wait()
    print(f"\nListening. Wake words: {', '.join(WAKE_WORDS)}\n")

    active_until = 0.0            # follow-up window: no wake word needed before this time
    while True:
        try:
            in_session = time.time() < active_until
            audio = listen(timeout=(active_until - time.time()) if in_session else None,
                           threshold=threshold)
            if audio is None or len(audio) == 0:
                continue

            text = transcribe(audio)
            if hallucination(text):
                continue
            print(f"[heard] {text}")

            woke, rest = strip_wake(text)
            if not woke and not in_session:
                continue                      # ignore chatter without wake word

            if is_stop(rest or text):
                beep_off.play()
                active_until = 0
                continue

            if len(rest) < 3:                 # only the wake word was said
                beep_on.play()
                speaker.say(GREETING["en"])
                speaker.wait()
                active_until = time.time() + FOLLOWUP_SECONDS
                continue

            answer(rest, speaker)
            speaker.wait()
            active_until = time.time() + FOLLOWUP_SECONDS

        except KeyboardInterrupt:
            print("\nBye")
            break
        except Exception as e:
            print(f"[error] {e}")
            try:
                speaker.say(ERROR_MSG)
                speaker.wait()
            except Exception:
                pass
            time.sleep(2)


if __name__ == "__main__":
    main()
