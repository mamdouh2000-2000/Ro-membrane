# Nextronic AquaPure AI — Smart RO Water Purification System (Raspberry Pi 3)

## Verified Raspberry Pi 3 Hardware Wiring
| Relay # | Component | Physical Pin | BCM GPIO |
|---|---|---|---|
| 1 | Valve 1 — Good Water | Pin 11 | BCM 17 |
| 2 | Valve 2 — Acid Dosing | Pin 15 | BCM 22 |
| 3 | Valve 3 — Base Dosing | Pin 16 | BCM 23 |
| 4 | Valve 4 — Water Inlet | Pin 37 | BCM 26 |
| 5 | Valve 5 — Drain / Bio-Flush | Pin 38 | BCM 20 |
| 6 | Main RO Pump (Verified) | Pin 36 | BCM 16 |
| 7 | Valve 6 — Aux / Backwash | Pin 13 | BCM 27 |

**Sensors:**
- **DS18B20 Temperature:** 1-Wire (`/sys/bus/w1/devices/28-*/w1_slave`)
- **ADS1115 (I2C Bus 1, `0x48`):** `AIN0` = TDS Before Filtration, `AIN1` = TDS After Filtration
- **Flow Sensor:** `BCM 24` (Physical Pin 18)
- **Float Switch:** `BCM 25` (Physical Pin 22, `pull_up=True`)

## Quick Deploy Into Your Existing Project Folder (No New Venv Needed)
```bash
# 1. Unzip directly inside your existing project directory
unzip -o nextronic-aquapure-ai-complete.zip
cd nextronic-aquapure-ai

# 2. Install only any missing packages in your CURRENT environment
pip install -r requirements.txt

# 3. Generate the 300,000-row water purification dataset (6 states x 50,000)
python3 generate_dataset.py

# 4. Train AI model + compile Fast-Forest + generate Confusion Matrices & 9 High-DPI Charts
python3 train_model.py

# 5. Launch the full platform (NO mic/speaker required!)
bash run_aquapure.sh
```

Open Dashboard from any laptop or phone on the same Wi-Fi:
`http://<RASPBERRY_PI_IP>:8080/`

## Optional Exhibition Gemini Live Voice Mode
When you connect a USB mic & speaker at the exhibition:
1. Run `bash setup_audio_pi.sh` (once)
2. Add your `GEMINI_API_KEY` in the **Gemini AI** tab (or `.env` file)
3. Click the **Gemini Live** button right in the web dashboard toolbar!
