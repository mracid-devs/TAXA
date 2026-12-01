#!/usr/bin/env bash
# One-shot installer for Raspberry Pi OS (Bookworm). Run:  bash install.sh
set -e
cd "$(dirname "$0")"

sudo apt update
sudo apt install -y python3-venv python3-pip libportaudio2 portaudio19-dev \
    libsdl2-mixer-2.0-0 libasound2-dev ffmpeg alsa-utils

python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt

# offline wake-word model ("Hey Taxa" detection runs on the Pi)
mkdir -p models && [ -d models/vosk-model-small-en-us-0.15 ] || { curl -sSfL -o models/m.zip https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip && unzip -q models/m.zip -d models && rm models/m.zip; }

[ -f .env ] || { cp .env.example .env; chmod 600 .env; echo ">> Edit .env and paste your Gemini key: nano .env"; }

# systemd service so it starts on boot
sed "s|__DIR__|$(pwd)|g; s|__USER__|$USER|g; s|__UID__|$(id -u)|g" taxadvisor.service | sudo tee /etc/systemd/system/taxadvisor.service >/dev/null
sudo systemctl daemon-reload
sudo loginctl enable-linger "$USER" || true
echo
echo "Installed. Next: nano .env  ->  ./venv/bin/python assistant.py  ->  sudo systemctl enable --now taxadvisor"
