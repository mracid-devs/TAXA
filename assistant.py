#!/usr/bin/env python3
"""
Taxadvisor AI - Sri Lankan tax voice assistant (Alexa-style) for Raspberry Pi.

Flow:  mic -> voice detection -> Gemini speech-to-text -> wake word check
       -> Gemini chat (streamed) -> sentence-by-sentence text-to-speech -> speaker

Languages: English, Sinhala, Tamil.  Topic: Sri Lankan tax only (enforced by prompt.txt).
"""
import argparse
import base64
import io
import os
import queue
import re
import signal
import sys
import threading
import time
import wave
from pathlib import Path

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
import requests
import sounddevice as sd
from dotenv import load_dotenv
from gtts import gTTS
from google import genai
from google.genai import types
from pygame import mixer

BASE = Path(__file__).parent
load_dotenv(BASE / ".env")

# ---------------------------------------------------------------- settings
API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
STT_MODEL = os.getenv("STT_MODEL", "gemini-3.5-flash-lite")
# Tried in order when the primary model is overloaded (503/429/timeout) or unavailable (404).
MODEL_FALLBACKS = [m.strip() for m in os.getenv(
    "MODEL_FALLBACKS", "gemini-3-flash-preview,gemini-3.1-flash-lite,gemini-3.5-flash").split(",") if m.strip()]
STT_LANGUAGE = os.getenv("STT_LANGUAGE", "en").strip()   # "" = auto-detect
TTS_MODEL = os.getenv("TTS_MODEL", "gemini-3.1-flash-tts-preview")
TTS_MODELS = [TTS_MODEL] + [m.strip() for m in os.getenv(
    "TTS_FALLBACKS", "gemini-2.5-flash-preview-tts,gemini-3.8-flash-lite-tts,gemini-3.8-flash-tts").split(",") if m.strip()]
TTS_VOICE = os.getenv("TTS_VOICE", "Kore")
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


def play_audio(data: bytes):
    mixer.music.load(io.BytesIO(data), "wav" if data[:4] == b"RIFF" else "mp3")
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


def gemini_tts(text: str, model: str) -> bytes:
    """One Gemini TTS call over plain REST (the SDK's speech_config shape is rejected by current TTS models)."""
    resp = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": API_KEY}, timeout=30,
        json={"contents": [{"parts": [{"text": text}]}],
              "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {
                  "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": TTS_VOICE}}}}})
    resp.raise_for_status()
    audio = base64.b64decode(resp.json()["candidates"][0]["content"]["parts"][0]["inlineData"]["data"])
    if audio[:4] == b"RIFF":                         # already a WAV file
        return audio
    out = io.BytesIO()                               # raw 24 kHz 16-bit mono PCM -> wrap as WAV
    with wave.open(out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
        w.writeframes(audio)
    return out.getvalue()


def synthesize(text: str) -> bytes:
    """All languages -> Gemini voice, trying each TTS model in turn.
    Sinhala is Gemini-only (no Google Translate TTS). English/Tamil may fall back to gTTS."""
    lang = detect_lang(text)
    err = None
    for m in dict.fromkeys(TTS_MODELS):              # de-duplicated, order kept
        try:
            return gemini_tts(text, m)
        except Exception as e:
            err = e
            print(f"[tts] {m} failed: {str(e)[:120]}")
    if lang == "si":
        raise RuntimeError(f"Gemini TTS unavailable for Sinhala: {err}")
    print("[tts] falling back to gTTS")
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
                play_audio(data)
            except Exception as e:
                print(f"[audio] playback failed: {e}")
            finally:
                self.audio_q.task_done()


def with_fallback(primary: str, call):
    """Run call(model) on the primary model, then on each fallback until one succeeds."""
    err = None
    for m in [primary] + [f for f in MODEL_FALLBACKS if f != primary] + [primary]:   # primary gets a 2nd chance
        try:
            return call(m)
        except Exception as e:
            err = e
            print(f"[gemini] {m} failed: {str(e)[:120]}")
    raise err


def _no_thinking(model: str) -> dict:
    """Disable 'thinking' on 2.5-flash models: lower latency, and it can't eat the output budget."""
    if model.startswith("gemini-2.5-flash"):
        return {"thinking_config": types.ThinkingConfig(thinking_budget=0)}
    return {}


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
    lang_hint = ("The speaker is speaking English; write the transcript in English."
                 if STT_LANGUAGE == "en" else
                 "The speaker uses English, Sinhala or Tamil; write each language in its own script.")
    wav_bytes = buf.getvalue()
    contents = [types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                  "Transcribe this audio exactly as spoken. Context: a Sri Lankan tax question to a voice "
                  "assistant called 'Hey Tax Advisor' (terms: PAYE, APIT, VAT, SSCL, TIN). " + lang_hint +
                  " Output ONLY the transcript. If there is no clear speech, output nothing."]
    r = with_fallback(STT_MODEL, lambda m: client.models.generate_content(
        model=m, contents=contents,
        config=types.GenerateContentConfig(temperature=0.0, **_no_thinking(m))))
    return (r.text or "").strip()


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
    contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                              parts=[types.Part(text=m["content"])])
                for m in history + [{"role": "user", "content": question}]]
    full, buf = "", ""

    def open_stream(m):
        it = client.models.generate_content_stream(
            model=m, contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT, temperature=0.4, max_output_tokens=500,
                **_no_thinking(m)))
        first = next(it)                     # connection errors surface here, before any speech
        return first, it

    first, it = with_fallback(CHAT_MODEL, open_stream)

    def chunks():
        yield first
        yield from it
    for chunk in chunks():
        delta = chunk.text or ""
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
        sys.exit("GEMINI_API_KEY missing. Copy .env.example to .env and add your key.")
    client = genai.Client(api_key=API_KEY, http_options=types.HttpOptions(
        api_version="v1beta", timeout=12000, retry_options=types.HttpRetryOptions(attempts=1)))

    init_audio()
    # SDL (pygame) installs its own SIGTERM handler that swallows the signal, which made
    # `systemctl stop/restart` hang until the 90 s kill. Re-install a real one after mixer init.
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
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
