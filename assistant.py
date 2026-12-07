#!/usr/bin/env python3
"""
Taxa - Sri Lankan tax voice assistant (Alexa-style) for Raspberry Pi.

Flow:  mic -> voice detection -> Gemini speech-to-text -> wake word check
       -> Gemini chat (streamed) -> sentence-by-sentence text-to-speech -> speaker

Languages: English, Sinhala, Tamil.  Topic: Sri Lankan tax only (enforced by prompt.txt).
"""
import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
import queue
import re
import signal
import socket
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
STT_LANGUAGE = os.getenv("STT_LANGUAGE", "").strip()     # "" = auto-detect (English/Sinhala/Tamil); "en" forces English
TTS_MODEL = os.getenv("TTS_MODEL", "gemini-3.1-flash-tts-preview")
TTS_MODELS = [TTS_MODEL] + [m.strip() for m in os.getenv(
    "TTS_FALLBACKS", "gemini-2.5-flash-preview-tts,gemini-3.8-flash-lite-tts,gemini-3.8-flash-tts").split(",") if m.strip()]
TTS_VOICE = os.getenv("TTS_VOICE", "Kore")
STORY_VOICE = os.getenv("STORY_VOICE", "Aoede")          # Ram Iswara story persona (prompt rule 12)
STORY_STYLE = ("Whisper softly and slowly, in a hushed, suspenseful, cinematic true-crime documentary "
               "style, with theatrical pauses: ")
STORY_MARKER = "[STORY]"
STORY_TEMPERATURE = 0.8
# Live API mode: after the wake word, talk to Gemini over one streaming audio session (answers start
# in about half a second) instead of the speech-to-text -> chat -> text-to-speech chain.
LIVE = os.getenv("LIVE", "0").strip().lower() in ("1", "true", "yes", "on")
LIVE_MODEL = os.getenv("LIVE_MODEL", "gemini-3.8-live")
LIVE_VOICE = os.getenv("LIVE_VOICE", os.getenv("TTS_VOICE", "Kore"))
LIVE_ALWAYS = os.getenv("LIVE_ALWAYS", "1").strip().lower() in ("1", "true", "yes", "on")   # stay connected, no separate wake step
LIVE_FOLLOWUP_SECONDS = float(os.getenv("LIVE_FOLLOWUP_SECONDS", "30"))   # conversation stays open this long after each answer
LIVE_KEEPALIVE_SECONDS = float(os.getenv("LIVE_KEEPALIVE_SECONDS", "5"))   # silent ping so the server never drops an idle session
LIVE_DEBUG = os.getenv("LIVE_DEBUG", "0").strip() in ("1", "true", "yes")
LIVE_SILENCE_MS = int(os.getenv("LIVE_SILENCE_MS", "500"))   # how long you must pause before it answers
FOLLOWUP_SECONDS = float(os.getenv("FOLLOWUP_SECONDS", "8"))
MIN_THRESHOLD = float(os.getenv("MIN_THRESHOLD", "500"))
MAX_THRESHOLD = float(os.getenv("MAX_THRESHOLD", "1200"))   # calibration can never set the trigger higher than this
SILENCE_SECONDS = float(os.getenv("SILENCE_SECONDS", "1.0"))
INPUT_DEVICE = os.getenv("INPUT_DEVICE")
INPUT_DEVICE = None if INPUT_DEVICE in (None, "") else (int(INPUT_DEVICE) if INPUT_DEVICE.isdigit() else INPUT_DEVICE)   # number or name, e.g. "cap"
WAKE_WORDS = [w.strip().lower() for w in os.getenv(
    "WAKE_WORDS", "hey taxa,හේයි ටැක්සා,ஹே டாக்சா").split(",") if w.strip()]
RESPONSE_DEADLINE_SECONDS = float(os.getenv("RESPONSE_DEADLINE_SECONDS", "30"))   # whole turn: STT + chat
PER_ATTEMPT_SECONDS = float(os.getenv("PER_ATTEMPT_SECONDS", "12"))               # one model try
CACHE_DIR = BASE / "cache"
MAX_HISTORY_TURNS = 8

RATE = 16000
BLOCK = 480                      # 30 ms
MAX_UTTERANCE_SECONDS = 15
MIN_UTTERANCE_SECONDS = 0.4

STOP_WORDS = ["stop", "cancel", "goodbye", "good bye", "bye", "bye bye", "that's all", "thank you", "thanks",
              "නවත්වන්න", "ස්තූතියි", "ස්තුතියි", "நிறுத்து", "நன்றி"]

SYSTEM_PROMPT = (BASE / "prompt.txt").read_text(encoding="utf-8")

# Fixed phrases, pre-recorded to CACHE_DIR so they still play when the internet is down.
PHRASES = {
    "ready": {
        "en": "Taxa is ready. Say, Hey Taxa.",
        "si": "ටැක්සා සූදානම්. හේයි ටැක්සා කියා කතා කරන්න.",
        "ta": "டாக்சா தயாராக உள்ளது. ஹே டாக்சா என்று சொல்லுங்கள்."},
    "greeting": {
        "en": "Yes, how can I help with Sri Lankan tax?",
        "si": "ඔව්, ශ්‍රී ලංකාවේ බදු ගැන මම ඔබට උදව් කරන්නේ කෙසේද?",
        "ta": "சொல்லுங்கள், இலங்கை வரி பற்றி நான் எப்படி உதவலாம்?"},
    "error": {
        "en": "Sorry, I am having trouble right now. Please try again.",
        "si": "සමාවෙන්න, මට දැන් ගැටලුවක් තිබේ. කරුණාකර නැවත උත්සාහ කරන්න.",
        "ta": "மன்னிக்கவும், இப்போது சிக்கல் உள்ளது. மீண்டும் முயற்சிக்கவும்."},
    "offline": {
        "en": "Sorry, I cannot reach the internet right now. Please check the connection and try again.",
        "si": "සමාවෙන්න, මට දැන් අන්තර්ජාලයට සම්බන්ධ විය නොහැක. සම්බන්ධතාව පරීක්ෂා කර නැවත උත්සාහ කරන්න.",
        "ta": "மன்னிக்கவும், இப்போது இணையத்தை அணுக முடியவில்லை. இணைப்பைச் சரிபார்த்து மீண்டும் முயற்சிக்கவும்."},
}

client = None
history = []                     # [{"role":..., "content":...}]


# ---------------------------------------------------------------- audio out
def init_audio():
    mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=2048)
    mixer.init()


def make_beep(freq=880, ms=120, vol=0.35):
    t = np.linspace(0, ms / 1000, int(44100 * ms / 1000), endpoint=False)
    wave_ = (np.sin(2 * np.pi * freq * t) * vol * 32767).astype(np.int16)
    return mixer.Sound(buffer=np.column_stack([wave_, wave_]).tobytes())


def make_chime(freqs=(523, 659, 784), note_ms=110, vol=0.35):
    """Short rising three-note chime (C5-E5-G5), generated in code: signals 'I am listening now'."""
    parts = []
    for f in freqs:
        t = np.linspace(0, note_ms / 1000, int(44100 * note_ms / 1000), endpoint=False)
        env = np.minimum(1, np.minimum(t, note_ms / 1000 - t) / 0.015)      # 15 ms fade in/out, no clicks
        parts.append(np.sin(2 * np.pi * f * t) * env)
    mono = (np.concatenate(parts) * vol * 32767).astype(np.int16)
    return mixer.Sound(buffer=np.column_stack([mono, mono]).tobytes())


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


def gemini_tts(text: str, model: str, voice: str = None) -> bytes:
    """One Gemini TTS call over plain REST (the SDK's speech_config shape is rejected by current TTS models)."""
    resp = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": API_KEY}, timeout=30,
        json={"contents": [{"parts": [{"text": text}]}],
              "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {
                  "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice or TTS_VOICE}}}}})
    resp.raise_for_status()
    audio = base64.b64decode(resp.json()["candidates"][0]["content"]["parts"][0]["inlineData"]["data"])
    if audio[:4] == b"RIFF":                         # already a WAV file
        return audio
    out = io.BytesIO()                               # raw 24 kHz 16-bit mono PCM -> wrap as WAV
    with wave.open(out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
        w.writeframes(audio)
    return out.getvalue()


def synthesize(text: str, story: bool = False, allow_gtts: bool = True) -> bytes:
    """All languages -> Gemini voice, trying each TTS model in turn.
    Sinhala is Gemini-only (no Google Translate TTS). English/Tamil may fall back to gTTS."""
    lang = detect_lang(text)
    err = None
    for m in dict.fromkeys(TTS_MODELS):              # de-duplicated, order kept
        try:
            return gemini_tts(STORY_STYLE + text if story else text, m, STORY_VOICE if story else None)
        except Exception as e:
            err = e
            print(f"[tts] {m} failed: {str(e)[:120]}")
    if lang == "si" or not allow_gtts:
        raise RuntimeError(f"Gemini TTS unavailable: {err}")
    print("[tts] falling back to gTTS")
    buf = io.BytesIO()
    gTTS(text=text, lang=lang).write_to_fp(buf)
    return buf.getvalue()


def online() -> bool:
    """Quick check that we can reach Google's API host (DNS + TCP)."""
    try:
        socket.create_connection(("generativelanguage.googleapis.com", 443), timeout=3).close()
        return True
    except OSError:
        return False


alert_sounds = []                # set in main(): played when a spoken message is impossible


def alert():
    for snd in alert_sounds:
        snd.play()
        time.sleep(snd.get_length() + 0.05)


def phrase_path(key: str, lang: str) -> Path:
    h = hashlib.md5(PHRASES[key][lang].encode("utf-8")).hexdigest()[:8]
    return CACHE_DIR / f"{key}_{lang}_{TTS_VOICE}_{h}.audio"


def store_phrase(key: str, lang: str, data: bytes):
    CACHE_DIR.mkdir(exist_ok=True)
    tmp = phrase_path(key, lang).with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(phrase_path(key, lang))


def warm_cache():
    """Background: record any missing fixed phrase (retries until the network allows it)."""
    while True:
        missing = [(k, l) for k in PHRASES for l in PHRASES[k] if not phrase_path(k, l).exists()]
        if not missing:
            print("[cache] all fixed phrases recorded")
            return
        if online():
            for k, l in missing:
                try:                                   # Gemini voice only, so the cached voice is consistent
                    store_phrase(k, l, synthesize(PHRASES[k][l], allow_gtts=False))
                except Exception as e:
                    print(f"[cache] {k}/{l} not recorded yet: {str(e)[:80]}")
                time.sleep(3)
        time.sleep(60)


def speak_phrase(speaker, key: str, lang: str = "en", allow_synth: bool = True):
    """Play a fixed phrase from the local cache; never blocks on the network for error messages."""
    lang = lang if lang in PHRASES[key] else "en"
    text, path = PHRASES[key][lang], phrase_path(key, lang)
    if path.exists():
        speaker.say(text, audio=path.read_bytes())
        return
    if allow_synth and online():
        try:
            data = synthesize(text, allow_gtts=(lang != "si"))
            store_phrase(key, lang, data) if data[:4] == b"RIFF" else None
            speaker.say(text, audio=data)
            return
        except Exception as e:
            print(f"[phrase] {key}/{lang}: {str(e)[:80]}")
    print(f"[phrase] '{key}/{lang}' unavailable offline; playing alert tone")
    alert()


class Thinking:
    """Soft repeating tick while a reply is being prepared, so the user knows it is working."""

    def __init__(self, tick):
        self.tick, self.stop_ev = tick, threading.Event()
        self.thread = None

    def start(self):
        if self.thread and self.thread.is_alive() and not self.stop_ev.is_set():
            return
        self.stop_ev = threading.Event()
        ev = self.stop_ev

        def run():
            if ev.wait(1.2):                 # quick answers need no sound
                return
            while not ev.is_set():
                self.tick.play()
                ev.wait(2.0)
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_ev.set()


class Speaker:
    """Synthesizes and plays sentences in the background so speech starts quickly."""

    def __init__(self):
        self.text_q = queue.Queue()
        self.audio_q = queue.Queue(maxsize=3)
        threading.Thread(target=self._synth_loop, daemon=True).start()
        threading.Thread(target=self._play_loop, daemon=True).start()

    def say(self, text, story=False, audio=None):
        text = text.strip()
        if text:
            self.text_q.put((text, story, audio))

    def wait(self):
        self.text_q.join()
        self.audio_q.join()

    def _synth_loop(self):
        while True:
            text, story, audio = self.text_q.get()
            try:
                self.audio_q.put(audio if audio else synthesize(text, story))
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


_deadline = 0.0                  # absolute time by which the current turn (STT + chat) must have a model reply


def with_fallback(primary: str, call):
    """call(model, timeout_ms) on the primary model, then each fallback, until one succeeds
    or the turn's overall deadline runs out."""
    err = None
    for m in [primary] + [f for f in MODEL_FALLBACKS if f != primary] + [primary]:   # primary gets a 2nd chance
        remaining = (_deadline - time.time()) if _deadline else PER_ATTEMPT_SECONDS
        if remaining < 1.5:
            print("[gemini] response deadline reached")
            break
        try:
            return call(m, int(min(PER_ATTEMPT_SECONDS, remaining) * 1000))
        except Exception as e:
            err = e
            print(f"[gemini] {m} failed: {str(e)[:120]}")
    raise err or TimeoutError("response deadline exceeded")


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
        for _ in range(int(1.5 * RATE / BLOCK)):
            b, _ = stream.read(BLOCK)
            levels.append(float(np.sqrt(np.mean(b.astype(np.float32) ** 2))))
    noise = float(np.median(levels))          # median: a cough or voice during startup can't inflate it
    thr = min(max(MIN_THRESHOLD, noise * 3), MAX_THRESHOLD)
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
                  "assistant called 'Taxa', woken by 'Hey Taxa' (terms: PAYE, APIT, VAT, SSCL, TIN). " + lang_hint +
                  " Output ONLY the transcript. If there is no clear speech, output nothing."]
    r = with_fallback(STT_MODEL, lambda m, ms: client.models.generate_content(
        model=m, contents=contents,
        config=types.GenerateContentConfig(temperature=0.0, http_options=types.HttpOptions(timeout=ms),
                                           **_no_thinking(m))))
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


def hallucination(text: str, in_session: bool = False) -> bool:
    """Speech models invent text on near-silence; ignore those. 'thank you' / 'bye' are only
    discarded when no conversation is active - inside one they are real goodbyes (see is_stop)."""
    low = text.lower().strip(" .!")
    junk = {"you", "thanks for watching"}
    if not in_session:
        junk |= {"thank you", "thanks", "bye"}
    return len(low) < 3 or low in junk


# do not split after abbreviations such as "Rs. 15,275" or "Mrs. Ram Iswara"
SENTENCE_END = re.compile(r"(?<!Rs\.)(?<!Mr\.)(?<!Mrs\.)(?<!St\.)(?<!Dr\.)(?<=[.!?।])\s+|\n+")


def answer(question: str, speaker: Speaker, on_speech=None):
    """Stream the model reply, handing each finished sentence to the speaker."""
    global history
    contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                              parts=[types.Part(text=m["content"])])
                for m in history + [{"role": "user", "content": question}]]
    # The assistant just offered the Ram Iswara story -> expressive 0.8 temperature for the telling.
    offered_story = bool(history) and "whole story" in history[-1]["content"].lower()
    temperature = STORY_TEMPERATURE if offered_story else 0.4

    def open_stream(m, ms):
        it = client.models.generate_content_stream(
            model=m, contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT, temperature=temperature, max_output_tokens=1500,
                http_options=types.HttpOptions(timeout=ms), **_no_thinking(m)))
        first = next(it)                     # connection errors surface here, before any speech
        return first, it

    first, it = with_fallback(CHAT_MODEL, open_stream)

    def chunks():
        yield first
        yield from it

    full, buf, raw = "", "", ""
    story, decided = False, False

    fired = False

    def speak(sent):
        nonlocal fired
        if on_speech and not fired:
            fired = True
            on_speech()                       # first sentence ready -> stop the "thinking" tick
        speaker.say(sent, story)

    def emit(text):
        nonlocal buf
        buf += text.replace("*", "").replace("#", "")
        parts = SENTENCE_END.split(buf)
        for sent in parts[:-1]:
            print(sent)
            speak(sent)
        buf = parts[-1]

    for chunk in chunks():
        delta = chunk.text or ""
        if not decided:                       # wait for enough text to see a leading [STORY] marker
            raw += delta
            if len(raw.lstrip()) < len(STORY_MARKER):
                continue
            decided = True
            story = raw.lstrip().startswith(STORY_MARKER)
            delta = raw.lstrip()[len(STORY_MARKER):] if story else raw
        full += delta
        emit(delta)
    if not decided:                           # very short reply, never reached marker length
        full = raw
        emit(raw)
    if buf.strip():
        print(buf)
        speak(buf)
    history += [{"role": "user", "content": question},
                {"role": "assistant", "content": full.strip()}]
    history = history[-MAX_HISTORY_TURNS * 2:]


# ---------------------------------------------------------------- live mode (Gemini Live API)
def _to_out(pcm24: bytes):
    """24 kHz mono 16-bit PCM from the Live API -> 44.1 kHz stereo pygame Sound."""
    x = np.frombuffer(pcm24, dtype=np.int16).astype(np.float32)
    if len(x) < 2:
        return None
    n = int(len(x) * 44100 / 24000)
    y = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.int16)
    return mixer.Sound(buffer=np.column_stack([y, y]).tobytes())


class LivePlayer:
    """Plays streamed audio chunks back-to-back as they arrive."""

    def __init__(self):
        self.q = queue.Queue()
        self.ch = mixer.Channel(1)
        self.inflight = 0
        self.last_busy = 0.0
        threading.Thread(target=self._run, daemon=True).start()

    def add(self, pcm: bytes):
        snd = _to_out(pcm)
        if snd is not None:
            self.inflight += 1
            self.q.put(snd)

    def _run(self):
        while True:
            snd = self.q.get()
            while self.ch.get_queue() is not None:
                time.sleep(0.003)
            self.ch.queue(snd) if self.ch.get_busy() else self.ch.play(snd)
            self.inflight -= 1

    def busy(self) -> bool:
        b = self.inflight > 0 or self.ch.get_busy()
        if b:
            self.last_busy = time.time()
        return b

    def gated(self) -> bool:
        """True while the speaker is (or just was) making sound - the mic must not hear it."""
        return self.busy() or time.time() - self.last_busy < 0.4


_live_client = None


def run_live(first_text, player, chime_fn) -> bool:
    """One spoken conversation over the Live API. first_text is sent immediately (the part of the wake
    sentence after 'Hey Taxa'); otherwise the mic is streamed. Ends after FOLLOWUP_SECONDS of
    quiet. Returns True if the assistant spoke (so the caller must not answer again)."""
    global _live_client
    st = {"spoke": False, "done": False, "last": time.time(), "t0": None}

    async def session_main():
        global _live_client
        if _live_client is None:
            _live_client = genai.Client(api_key=API_KEY, http_options=types.HttpOptions(api_version="v1beta"))
        cfg = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=SYSTEM_PROMPT,
            speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=LIVE_VOICE))),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(silence_duration_ms=LIVE_SILENCE_MS)))
        loop = asyncio.get_running_loop()
        mic_q = asyncio.Queue(maxsize=200)

        def on_mic(indata, frames, t, status):
            if st["done"] or player.gated():
                return                                  # never stream our own voice back
            try:
                loop.call_soon_threadsafe(mic_q.put_nowait, indata.tobytes())
            except Exception:
                pass

        async with _live_client.aio.live.connect(model=LIVE_MODEL, config=cfg) as sess:
            print(f"[live] connected ({LIVE_MODEL})")
            if first_text:
                st["t0"] = time.time()
                await sess.send_realtime_input(text=first_text)
                st["last"] = time.time()

            async def sender():
                with sd.InputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=1600,
                                    device=INPUT_DEVICE, callback=on_mic):
                    while not st["done"]:
                        try:
                            chunk = await asyncio.wait_for(mic_q.get(), 0.2)
                        except asyncio.TimeoutError:
                            continue
                        await sess.send_realtime_input(
                            audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={RATE}"))

            async def receiver():
                heard = said = ""
                while not st["done"]:
                    async for m in sess.receive():
                        sc = m.server_content
                        if m.data:
                            if not st["spoke"]:
                                st["spoke"] = True
                                if st["t0"]:
                                    print(f"[live] first audio after {time.time() - st['t0']:.2f}s")
                            player.add(m.data)
                            st["last"] = time.time()
                        if sc:
                            if sc.input_transcription and sc.input_transcription.text:
                                heard += sc.input_transcription.text
                                st["last"] = time.time()
                            if sc.output_transcription and sc.output_transcription.text:
                                said += sc.output_transcription.text
                            if sc.turn_complete:
                                if heard.strip():
                                    print(f"[heard] {heard.strip()}")
                                print(f"[live] {said.strip()}")
                                stop = bool(heard.strip()) and is_stop(heard.strip())
                                heard = said = ""
                                st["t0"] = None
                                while player.busy():
                                    await asyncio.sleep(0.02)
                                if stop:
                                    st["done"] = True
                                    return
                                await loop.run_in_executor(None, chime_fn)      # "I am listening again"
                                st["last"] = time.time()

            async def watchdog():
                start = time.time()
                while not st["done"]:
                    await asyncio.sleep(0.1)
                    if not player.busy() and time.time() - st["last"] > FOLLOWUP_SECONDS:
                        break
                    if time.time() - start > 600:
                        break

            tasks = [asyncio.create_task(c()) for c in (sender, receiver, watchdog)]
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for d in done:
                    d.result()                          # surface errors
            finally:
                st["done"] = True
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    try:
        asyncio.run(session_main())
    except Exception as e:
        print(f"[live] ended: {str(e)[:150]}")
    while player.busy():
        time.sleep(0.05)
    return st["spoke"]


ALWAYS_RULES = """

LIVE STREAM RULES (highest priority):
Your name is Taxa. The device sends you audio only after the user said the wake phrase "Hey Taxa" (that phrase is
removed before you hear it), and for a short follow-up window after each of your answers. Whatever the user asks
now is addressed to you: answer it right away, briefly. Never greet or ask "how can I help" unprompted. If you
only hear noise, silence or unclear sounds, say nothing at all."""

_live_box = {"handle": None}      # session-resumption handle so a dropped connection keeps its context


class WakeWord:
    """Offline 'Hey Taxa' detector (Vosk small model, grammar-restricted): runs on the Pi, no network, ~20 ms."""
    PATTERN = re.compile(r"\b(hey )?(taxa|tax a)\b")

    def __init__(self):
        from vosk import Model, KaldiRecognizer, SetLogLevel
        SetLogLevel(-1)
        path = os.getenv("WAKE_MODEL", str(BASE / "models" / "vosk-model-small-en-us-0.15"))
        self._Rec = KaldiRecognizer
        self.model = Model(path)
        self.grammar = json.dumps(["hey taxa", "hey tax a", "taxa", "tax a", "[unk]"])
        self.reset()

    def reset(self):
        self.rec = self._Rec(self.model, RATE, self.grammar)

    def feed(self, pcm: bytes) -> bool:
        if self.rec.AcceptWaveform(pcm):
            text = json.loads(self.rec.Result()).get("text", "")
        else:
            text = json.loads(self.rec.PartialResult()).get("partial", "")
        if LIVE_DEBUG and text and text != getattr(self, "_last", None):
            print(f"[wake-debug] hears: {text!r}")
        self._last = text
        if self.PATTERN.search(text):
            self.reset()
            return True
        return False


def make_wake_detector():
    try:
        return WakeWord()
    except Exception as e:
        print(f"[wake] offline wake-word detector unavailable ({str(e)[:100]})")
        return None


def _always_cfg():
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=SYSTEM_PROMPT + ALWAYS_RULES,
        speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=LIVE_VOICE))),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(silence_duration_ms=LIVE_SILENCE_MS)),
        session_resumption=types.SessionResumptionConfig(handle=_live_box["handle"]),
        context_window_compression=types.ContextWindowCompressionConfig(sliding_window=types.SlidingWindow()))


async def _always_session(player, chime_fn, threshold, detector, wake_fn=None, max_seconds=None):
    """One connection of the always-on session. Audio is streamed only while the 'gate' is open:
    it opens when the offline detector hears 'Hey Taxa' and closes after FOLLOWUP_SECONDS of quiet."""
    global _live_client
    if _live_client is None:
        _live_client = genai.Client(api_key=API_KEY, http_options=types.HttpOptions(api_version="v1beta"))
    loop = asyncio.get_running_loop()
    out_q = asyncio.Queue(maxsize=300)
    work_q = queue.Queue(maxsize=100)
    st = {"open": False, "pending": False, "last_voice": 0.0, "reply_done": 0.0, "done": False}

    def push(b):
        try:
            loop.call_soon_threadsafe(out_q.put_nowait, b)
        except Exception:
            pass

    def on_mic(indata, frames, t, status):                      # audio thread: just hand the block over
        if not st["done"]:
            try:
                work_q.put_nowait(indata.tobytes())
            except queue.Full:
                pass

    def worker():                                               # gate logic + wake word, off the audio thread
        pre = []
        while not st["done"]:
            try:
                b = work_q.get(timeout=0.2)
            except queue.Empty:
                continue
            now = time.time()
            if player.gated():                                  # never listen to our own voice
                pre.clear()
                continue
            level = float(np.sqrt(np.mean(np.frombuffer(b, dtype=np.int16).astype(np.float32) ** 2)))
            if st["open"]:
                push(b)
                if level > threshold:
                    st["last_voice"] = now; st["pending"] = True
                idle_from = max(st["last_voice"], st["reply_done"])
                if (not st["pending"] and now - idle_from > LIVE_FOLLOWUP_SECONDS) or \
                   (st["pending"] and now - st["last_voice"] > 20):      # nothing came back: give up waiting
                    st["open"] = False; st["pending"] = False
                    detector.reset(); pre.clear()
                    print("[live] gate closed - say 'Hey Taxa'")
            else:
                pre.append(b); del pre[:-30]                    # keep the last 3 s so the whole sentence is sent
                if detector.feed(b):
                    print("[wake] Hey Taxa")
                    if wake_fn:
                        wake_fn()                               # instant "I heard you" tick (not gated)
                    st["open"] = True; st["pending"] = False
                    st["last_voice"] = now; st["reply_done"] = now
                    for x in pre[-3:]:                          # 0.3 s lead-in only: the wake phrase itself is not sent
                        push(x)
                    pre.clear()

    async with _live_client.aio.live.connect(model=LIVE_MODEL, config=_always_cfg()) as sess:
        print(f"[live] connected ({LIVE_MODEL}); say 'Hey Taxa'")
        t_start = time.time()
        threading.Thread(target=worker, daemon=True).start()

        async def sender():
            silence = bytes(3200)                               # 100 ms of digital silence
            last_sent = time.time()
            with sd.InputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=1600,
                                device=INPUT_DEVICE, callback=on_mic):
                while not st["done"]:
                    try:
                        chunk = await asyncio.wait_for(out_q.get(), 0.2)
                    except asyncio.TimeoutError:
                        if max_seconds and time.time() - t_start > max_seconds:
                            return
                        if time.time() - last_sent >= LIVE_KEEPALIVE_SECONDS:      # idle: keep the session alive
                            await sess.send_realtime_input(
                                audio=types.Blob(data=silence, mime_type=f"audio/pcm;rate={RATE}"))
                            last_sent = time.time()
                        continue
                    await sess.send_realtime_input(audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={RATE}"))
                    last_sent = time.time()

        async def receiver():
            heard = said = ""
            first = True
            while not st["done"]:
                async for m in sess.receive():
                    if m.go_away is not None:
                        print("[live] server asked to reconnect")
                        return
                    u = m.session_resumption_update
                    if u is not None and u.new_handle:
                        _live_box["handle"] = u.new_handle
                    sc = m.server_content
                    if LIVE_DEBUG and sc and sc.input_transcription and sc.input_transcription.text:
                        print(f"[live-debug] heard so far: {sc.input_transcription.text!r}")
                    if m.data:
                        if first:
                            first = False
                            print("[live] speaking")
                        player.add(m.data)
                    if sc:
                        if sc.input_transcription and sc.input_transcription.text:
                            heard += sc.input_transcription.text
                        if sc.output_transcription and sc.output_transcription.text:
                            said += sc.output_transcription.text
                        if sc.turn_complete:
                            if heard.strip():
                                print(f"[heard] {heard.strip()}")
                            if said.strip():
                                print(f"[live] {said.strip()}")
                            spoke = not first
                            heard = said = ""; first = True
                            if spoke:
                                while player.busy():
                                    await asyncio.sleep(0.02)
                                await loop.run_in_executor(None, chime_fn)     # "listening again"
                            st["pending"] = False
                            st["reply_done"] = time.time()

        tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for d in done:
                d.result()
        finally:
            st["done"] = True
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def run_live_always(player, chime_fn, threshold, detector, wake_fn=None, max_seconds=None, once=False):
    """Keep one Live session open forever; reconnect on any drop. Never returns unless once=True."""
    fails = 0
    while True:
        began = time.time()
        try:
            asyncio.run(_always_session(player, chime_fn, threshold, detector, wake_fn, max_seconds))
            fails = 0
        except KeyboardInterrupt:
            raise
        except Exception as e:
            fails = 0 if time.time() - began > 30 else fails + 1       # a long-lived session that ends is normal
            print(f"[live] connection lost: {str(e)[:120]} (retry {fails})")
            if "session not found" in str(e).lower() or fails >= 3:
                _live_box["handle"] = None                             # stale resumption handle: start a fresh session
            if fails >= 3:
                alert()                                                  # tone: cannot reach the service
        if once:
            return
        time.sleep(min(30, 1 + 2 * fails))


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
    alert_sounds[:] = [make_beep(440, 220), make_beep(330, 320)]

    if args.test_speaker:
        for t in ["Hello, this is Taxa.", "ආයුබෝවන්, මම ටැක්සා.",
                  "வணக்கம், நான் டாக்சா."]:
            speaker.say(t)
        speaker.wait()
        return

    beep_on, beep_off = make_beep(880), make_beep(520)
    chime = make_chime()

    def listening_chime():                    # blocks until finished so the mic never hears it
        chime.play()
        time.sleep(chime.get_length() + 0.05)
    thinking = Thinking(make_beep(660, 70, 0.18))
    live_player = LivePlayer() if LIVE else None
    if LIVE:
        print(f"[live] mode ON, model {LIVE_MODEL}")
    detector = make_wake_detector() if (LIVE and LIVE_ALWAYS) else None
    if not detector:                          # spoken phrases / text-to-speech are not used by the always-on live mode
        threading.Thread(target=warm_cache, daemon=True).start()
    threshold = calibrate()
    if not detector:
        speak_phrase(speaker, "ready", "en")
        speaker.wait()
    listening_chime()
    print(f"\nListening. Wake words: {', '.join(WAKE_WORDS)}\n")

    if detector:                              # always-on Live session, offline wake word, no STT step at all
        try:
            run_live_always(live_player, listening_chime, threshold, detector, wake_fn=make_beep(660, 90, 0.25).play)
        except KeyboardInterrupt:
            print("\nBye")
        return

    global _deadline
    active_until = 0.0            # follow-up window: no wake word needed before this time
    last_lang = "en"              # language of the last thing the user said (for fixed phrases)
    while True:
        try:
            if active_until and time.time() >= active_until:
                history.clear()                   # follow-up window closed: next person starts fresh
                active_until = 0.0
            in_session = time.time() < active_until
            audio = listen(timeout=(active_until - time.time()) if in_session else None,
                           threshold=threshold)
            if audio is None or len(audio) == 0:
                continue

            _deadline = time.time() + RESPONSE_DEADLINE_SECONDS
            if in_session:
                thinking.start()                  # an answer is expected, no wake word needed
            text = transcribe(audio)
            if hallucination(text, in_session):
                continue
            print(f"[heard] {text}")
            last_lang = detect_lang(text)

            woke, rest = strip_wake(text)
            if not woke and not in_session:
                continue                          # ignore chatter without wake word

            if is_stop(rest or text):
                thinking.stop()
                beep_off.play()
                history.clear()
                active_until = 0
                continue

            if len(rest) < 3:                     # only the wake word was said
                thinking.stop()
                beep_on.play()
                speak_phrase(speaker, "greeting", last_lang)
                speaker.wait()
                listening_chime()
                if LIVE and run_live(None, live_player, listening_chime):
                    active_until = 0                  # the live session handled the whole conversation
                else:
                    active_until = time.time() + FOLLOWUP_SECONDS
                continue

            if LIVE:                                  # question came with the wake word: answer it live
                thinking.stop()
                if run_live(rest, live_player, listening_chime):
                    active_until = 0
                    continue
                print("[live] unavailable, using the standard pipeline")
            thinking.start()
            answer(rest, speaker, on_speech=thinking.stop)
            speaker.wait()
            listening_chime()
            active_until = time.time() + FOLLOWUP_SECONDS

        except KeyboardInterrupt:
            print("\nBye")
            break
        except Exception as e:
            print(f"[error] {e}")
            thinking.stop()
            try:                                  # never depends on the network: cached phrase or alert tone
                speak_phrase(speaker, "offline" if not online() else "error", last_lang, allow_synth=False)
                speaker.wait()
            except Exception:
                pass
            time.sleep(2)
        finally:
            thinking.stop()


if __name__ == "__main__":
    main()
