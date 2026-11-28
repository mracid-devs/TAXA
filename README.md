# Taxadvisor AI – Sri Lankan Tax Voice Assistant (Raspberry Pi + OpenAI)

An Alexa-style smart speaker. Say **"Hey Tax Advisor, …"** and ask about Sri Lankan tax.
It answers out loud in the language you spoke: **English, Sinhala or Tamil**. It refuses all other topics.

```
mic → voice detection → OpenAI speech-to-text → wake word → OpenAI chat (streamed)
    → sentence-by-sentence text-to-speech → speaker
```

## Equipment needed

| # | Item | Notes |
|---|---|---|
| 1 | Raspberry Pi 4 or 5 (2 GB RAM or more) | Pi 5 needs the 27 W USB-C supply; Pi 4 needs 5 V 3 A |
| 2 | Power supply | Official Raspberry Pi USB-C adapter recommended |
| 3 | microSD card, 16 GB+ (Class 10 / A1) | Flashed with Raspberry Pi OS (64-bit) Bookworm |
| 4 | **USB microphone** or **USB speakerphone** | Easiest option. The Pi has no microphone input of its own |
| 5 | Speaker | Powered speaker with 3.5 mm plug, or USB speaker, or Bluetooth speaker |
| 6 | Internet | Wi-Fi or Ethernet cable |
| 7 | Case + heatsink/fan (optional) | Pi 5 runs warm in a closed case |
| 8 | Your Mac/PC | Used to flash the card and copy files |

**Easiest hardware choice:** one USB conference speakerphone (e.g. Anker PowerConf S3, Jabra Speak 410). It has microphone, speaker and echo cancellation in one box, so no wiring and the assistant won't hear itself.

> Do **not** plug a bare 3.5 mm microphone into the Pi – the headphone jack is output only.
> Cheap USB sound card + a normal mic also works.

### Optional parts for status LEDs/button (not required)
Not used by the program. If you add them later: 2 LEDs, 2 × 330 Ω resistors, 1 push button, jumper wires, breadboard.

## Wiring

**Option A – USB speakerphone (recommended, no wiring)**
```
[Pi USB-A port] ───USB cable──► [USB speakerphone]
[Pi USB-C]      ◄── power adapter
```

**Option B – USB microphone + powered speaker**
```
                       ┌───────────────── Raspberry Pi ─────────────────┐
 USB microphone ─────► │ USB-A (blue USB 3.0 port)                      │
 Powered speaker ◄──── │ 3.5 mm audio jack (headphone out)              │
 Ethernet (optional) ─►│ RJ45                                           │
 Power adapter ──────► │ USB-C                                          │
                       └────────────────────────────────────────────────┘
```
Pi 5 has **no** 3.5 mm jack. Use a USB speaker, Bluetooth speaker, HDMI monitor audio, or a USB sound card (USB → 3.5 mm) instead.

**Option C – Bluetooth speaker:** pair it from the desktop Bluetooth icon, or `bluetoothctl` (`scan on`, `pair <MAC>`, `connect <MAC>`, `trust <MAC>`), and select it as the output device.

Keep the microphone **away from the speaker** (at least 30 cm, ideally facing away), otherwise the assistant hears its own voice.

**Optional LED/button wiring** (GPIO, if you extend the code):
```
GPIO17 ──► 330Ω ──► LED(+, long leg) ──► GND   (green: listening)
GPIO27 ──► 330Ω ──► LED(+, long leg) ──► GND   (red: thinking)
GPIO22 ──► button ──► GND                      (push-to-talk, use internal pull-up)
```

## Software you need
- An OpenAI API key with billing enabled – https://platform.openai.com/api-keys
- Raspberry Pi Imager – https://www.raspberrypi.com/software/ (you already have `imager_2.0.10.dmg`)

## 0. Prepare the Pi (first time only)
1. Open **Raspberry Pi Imager** → choose your Pi model → **Raspberry Pi OS (64-bit)** → choose the SD card.
2. Click **Next → Edit Settings** and set:
   - Hostname: `taxadvisor`
   - Username and a **strong password** (choose your own; don't reuse a written-down one)
   - Wi-Fi name/password and country `LK`
   - **Services → Enable SSH** (password authentication)
3. Write the card, put it in the Pi, connect USB mic/speaker, power on, wait ~2 minutes.
4. From your Mac Terminal, test the connection:
   ```bash
   ssh <username>@taxadvisor.local
   ```
   Type `yes` the first time, then your password. If `.local` doesn't work, find the IP in your router or with Angry IP Scanner (you have it in this folder) and use `ssh <username>@<ip>`.
   Type `exit` to come back to your Mac.

> ⚠️ **Security:** an API key was pasted in plain chat while this was built. Treat it as leaked:
> go to the OpenAI dashboard, **revoke it and create a new one**. Put the new key only in `.env` on the Pi.
> Also set a monthly spending limit in the OpenAI dashboard.

## 1. Copy the folder from your Mac to the Pi
Open **Terminal** on your Mac (not on the Pi) and run:
```bash
cd "/Users/sureng/Documents/Tax Advisor AI Device Project"
scp -r openai-taxadvisor <username>@taxadvisor.local:~/
```
Replace `<username>` with the user you made in step 0 (use `<username>@<pi-ip>` if `.local` fails). Enter the Pi password. The folder lands in `/home/<username>/openai-taxadvisor`.

Then log in to the Pi:
```bash
ssh <username>@taxadvisor.local
cd ~/openai-taxadvisor
```

Alternatives:
- **Re-copy after edits** (only changed files): `rsync -av --exclude venv --exclude .env openai-taxadvisor <username>@taxadvisor.local:~/`
- **USB stick:** copy the folder to the stick, plug into the Pi, then `cp -r /media/<username>/<stick-name>/openai-taxadvisor ~/`
- **Graphical:** use Cyberduck or FileZilla, protocol SFTP, host `taxadvisor.local`, port 22.
- **Edit directly on the Pi** with `nano <file>` if you only need small changes (e.g. `nano prompt.txt`).

## 2. Install (one command)
On the Pi (inside the SSH session, in `~/openai-taxadvisor`):
```bash
cd ~/openai-taxadvisor
bash install.sh
```
This installs system packages, creates a Python virtual environment, installs the libraries, and registers an auto-start service.

## 3. Add your API key
```bash
nano .env
```
Set `OPENAI_API_KEY=` to your **new** key. Save with `Ctrl+O`, `Enter`, `Ctrl+X`.

## 4. Test the audio
```bash
./venv/bin/python assistant.py --devices        # lists microphones/speakers
./venv/bin/python assistant.py --test-speaker   # speaks English, Sinhala, Tamil
```
- No sound? Set the output in `sudo raspi-config` → System Options → Audio, or adjust volume with `alsamixer`.
- Wrong microphone? Note its number from `--devices` and set `INPUT_DEVICE=<number>` in `.env`.

## 5. Run
```bash
./venv/bin/python assistant.py
```
It calibrates room noise, says it is ready, then waits. Try:

| You say | It does |
|---|---|
| "Hey Tax Advisor" | beeps/says "Yes, how can I help…", then listens |
| "Hey Tax Advisor, what is the VAT rate?" | answers in one go |
| (within 8 s of an answer) "And the registration threshold?" | follow-up, no wake word needed |
| "Stop" / "Thank you" / "නවත්වන්න" / "நிறுத்து" | ends the conversation window |
| "Hey Tax Advisor, what's the weather?" | politely refuses (tax only) |

Ask in Sinhala or Tamil and it answers in that language. Say the wake phrase in English
(or Sinhala/Tamil forms listed in `.env`).

## 6. Start automatically on boot
```bash
sudo systemctl enable --now taxadvisor
journalctl -u taxadvisor -f        # live logs
sudo systemctl restart taxadvisor  # after editing .env or prompt.txt
```

## Customising
| File | Purpose |
|---|---|
| `prompt.txt` | The assistant's rules and tax facts. **Update rates here** when the law changes. |
| `.env` | Key, models, wake words, microphone sensitivity, follow-up time |
| `assistant.py` | The program |

Common tweaks in `.env`:
- Triggers on noise / TV → raise `MIN_THRESHOLD` (e.g. 800).
- Doesn't hear you → lower it (e.g. 300).
- Cuts you off mid-sentence → raise `SILENCE_SECONDS` to 1.4.
- Better quality voice/answers → `CHAT_MODEL=gpt-4o` (costs more).
- Different English voice → `TTS_VOICE` = alloy, nova, shimmer, echo, onyx, fable…

## How it works (the "advanced" bits)
- **Adaptive microphone** – measures room noise at start and sets the threshold automatically.
- **Wake word with follow-ups** – like Alexa, you can keep chatting for a few seconds without repeating it.
- **Streaming** – speech starts after the first sentence is generated rather than waiting for the full answer.
- **Right voice per language** – English uses OpenAI voices; Sinhala/Tamil use Google TTS, which pronounces them better.
- **Memory** – remembers the last 8 exchanges so "and for companies?" works.
- **Guard rails** – prompt restricts to Sri Lankan tax and the 3 languages; ignores silence hallucinations.
- **Self-healing** – retries failed API calls, speaks an error message, and systemd restarts it if it crashes.

## Troubleshooting
| Problem | Fix |
|---|---|
| `OPENAI_API_KEY missing` | Check `.env` exists in this folder and has the key |
| `PortAudio error / no device` | Plug in the mic, run `--devices`, set `INPUT_DEVICE` |
| Works by hand but silent as a service | Run `sudo loginctl enable-linger $USER`, then reboot |
| Sinhala/Tamil speech silent | Needs internet (Google TTS); check connection |
| Wake word not recognised | Add how it was transcribed (shown as `[heard] …` in the logs) to `WAKE_WORDS` |

## Notes
- Uses the internet; each question costs a small amount of API credit (cents or less with `gpt-4o-mini`).
- Tax figures live in `prompt.txt` and are only as current as you keep them. The assistant is guidance, not legal advice.
- Wake-word detection is done by transcribing speech, so the Pi sends short audio clips to OpenAI whenever it hears sound.
  For a fully offline wake word, you can later add `openwakeword` or Picovoice Porcupine.
