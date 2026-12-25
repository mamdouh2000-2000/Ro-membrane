#!/usr/bin/env bash
# Optional: Run ONLY if you plan to use Gemini Live Voice Mode with mic/speaker at the exhibition.
set -e
sudo apt-get update
sudo apt-get install -y pipewire pipewire-pulse wireplumber libportaudio2 pulseaudio-utils
pip install sounddevice
echo "[OK] Optional audio stack ready for Gemini Live Voice Mode."
