import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
SENSOR_LOGS_DIR = BASE_DIR / "sensor_logs"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
UPLOADS_DIR = BASE_DIR / "uploads"

MODEL_PATH = MODELS_DIR / "aquapure_model.joblib"
CAL_PATH = DATA_DIR / "calibration.json"
META_PATH = DATA_DIR / "states_metadata.json"
DATASET_CSV_PATH = DATA_DIR / "aquapure_multistate_dataset.csv"
REAL_CSV_PATH = DATA_DIR / "aquapure_real_dataset.csv"
STATE_JSON_PATH = DATA_DIR / "latest_state.json"
COMMAND_JSON_PATH = DATA_DIR / "command.json"
CONFIG_JSON_PATH = DATA_DIR / "aquapure_config.json"
RULES_JSON_PATH = DATA_DIR / "automation_rules.json"
RUNTIME_LOG_CSV = LOGS_DIR / "runtime_telemetry.csv"
MEMORY_DB_PATH = BASE_DIR / "aquapure_memory.sqlite3"
ENV_FILE = BASE_DIR / ".env"

for _d in (DATA_DIR, LOGS_DIR, SENSOR_LOGS_DIR, MODELS_DIR, REPORTS_DIR, UPLOADS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Brand Identity ---
BRAND_NAME = os.getenv("BRAND_NAME", "Nextronic AquaPure")
BRAND_BADGE = os.getenv("BRAND_BADGE", "AQ")

# --- Raspberry Pi 3 Hardware Pin Mapping (Verified Wiring) ---
# Physical Pin -> BCM GPIO mapping:
#   Valve 1 (Pin 11) -> BCM 17
#   Valve 2 (Pin 15) -> BCM 22
#   Valve 3 (Pin 16) -> BCM 23
#   Valve 4 (Pin 37) -> BCM 26
#   Valve 5 (Pin 38) -> BCM 20
#   Pump    (Pin 36) -> BCM 16  (verified working)
#   Valve 6 (Pin 13) -> BCM 27
DEFAULT_RELAYS = {
    1: {"name": "Valve 1 - Good Water", "bcm": 17, "phys_pin": 11, "role": "valve", "desc": "Purified RO outlet valve"},
    2: {"name": "Valve 2 - Acid Dosing", "bcm": 22, "phys_pin": 15, "role": "valve", "desc": "Acid / pH-down dosing path"},
    3: {"name": "Valve 3 - Base Dosing", "bcm": 23, "phys_pin": 16, "role": "valve", "desc": "Alkaline / pH-up dosing path"},
    4: {"name": "Valve 4 - Water Inlet", "bcm": 26, "phys_pin": 37, "role": "valve", "desc": "Raw feed water inlet valve"},
    5: {"name": "Valve 5 - Drain / Bio-Flush", "bcm": 20, "phys_pin": 38, "role": "valve", "desc": "Reject / microbial flush drain"},
    6: {"name": "Main RO Pump", "bcm": 16, "phys_pin": 36, "role": "pump", "desc": "High-pressure RO booster pump"},
    7: {"name": "Valve 6 - Aux / Backwash", "bcm": 27, "phys_pin": 13, "role": "valve", "desc": "Auxiliary / membrane backwash valve"},
}

ACTIVE_LOW = True

# --- Sensors ---
I2C_BUS = 1
ADS_ADDRESS = 0x48
ADS_TDS_BEFORE_CH = 1   # AIN0
ADS_TDS_AFTER_CH = 0    # AIN1
FLOW_GPIO = 24          # Physical Pin 18 -> BCM 24
FLOAT_GPIO = 25         # Physical Pin 22 -> BCM 25
FLOW_PULSES_PER_LITER = 450.0   # YF-S201 typical factor (adjustable from Web UI)

# --- 6 Water Purification AI States ---
STATE_DEFS = [
    {
        "state_id": 0,
        "state_name": "PURE_OPTIMAL",
        "short_name": "PURE",
        "title": "Pure Optimal Water",
        "title_ar": "مياه نقية مثالية",
        "binary_label": 0,
        "alert_level": 0,
        "color": "#10b981",
        "advice": "RO purification is operating at peak efficiency. Safe pure water directed to output tank.",
    },
    {
        "state_id": 1,
        "state_name": "ACIDIC_WATER",
        "short_name": "ACID",
        "title": "Acidic Water Condition",
        "title_ar": "حالة مياه حمضية (Acid)",
        "binary_label": 1,
        "alert_level": 1,
        "color": "#f59e0b",
        "advice": "Acidic chemical signature detected. Engage alkaline neutralization path and monitor post-RO TDS.",
    },
    {
        "state_id": 2,
        "state_name": "ALKALINE_BASE_WATER",
        "short_name": "BASE",
        "title": "Alkaline / Base Water Condition",
        "title_ar": "حالة مياه قلوية (Base)",
        "binary_label": 1,
        "alert_level": 1,
        "color": "#38bdf8",
        "advice": "High-alkalinity / carbonate scaling signature detected. Engage acid dosing neutralization and protect RO membrane.",
    },
    {
        "state_id": 3,
        "state_name": "MICROBIAL_BIO_RISK",
        "short_name": "BIO_RISK",
        "title": "Microbial / Bio-Contamination Risk",
        "title_ar": "خطر كائنات دقيقة / تلوث بيولوجي",
        "binary_label": 1,
        "alert_level": 2,
        "color": "#a78bfa",
        "advice": "Warm stagnation & organic conductivity creep indicate microbial bio-risk. Divert to drain/sanitization flush.",
    },
    {
        "state_id": 4,
        "state_name": "HIGH_TDS_SALINITY",
        "short_name": "HIGH_TDS",
        "title": "High TDS / Salinity Overload",
        "title_ar": "ملوحة عالية / إجهاد الغشاء",
        "binary_label": 1,
        "alert_level": 2,
        "color": "#fb923c",
        "advice": "Feed salinity or post-RO TDS exceeded safe limits. Run membrane flush/backwash cycle and divert reject water.",
    },
    {
        "state_id": 5,
        "state_name": "FLOW_OR_TANK_FAULT",
        "short_name": "FAULT",
        "title": "Hydraulic Fault / Tank Full Protection",
        "title_ar": "عطل تدفق / حماية الخزان الممتلئ",
        "binary_label": 1,
        "alert_level": 2,
        "color": "#ef4444",
        "advice": "Zero flow dry-run or full-tank float cutoff triggered. Pump halted immediately to protect hardware.",
    },
]

# Default State -> Relay Automation Map (100% editable live from the Web UI "Automation Map" tab)
DEFAULT_AUTOMATION_RULES = {
    "auto_execute": False,
    "safety_interlock_v2_v3": True,   # Prevent Acid (V2) and Base (V3) running together
    "safety_pump_require_flow_path": True,
    "high_accuracy_threshold": 0.90,
    "relays_meta": DEFAULT_RELAYS,
    "state_map": {
        "PURE_OPTIMAL":        {"relays": [1, 4, 6], "note": "Open Inlet (V4) + Good Water (V1) + Main RO Pump"},
        "ACIDIC_WATER":        {"relays": [3, 4, 6], "note": "Open Base Neutralizer (V3) + Inlet (V4) + Main Pump"},
        "ALKALINE_BASE_WATER": {"relays": [2, 4, 6], "note": "Open Acid Neutralizer (V2) + Inlet (V4) + Main Pump"},
        "MICROBIAL_BIO_RISK":  {"relays": [4, 5, 6, 7], "note": "Divert to Bio-Flush Drain (V5) + Aux/Sanitize (V6) + Pump"},
        "HIGH_TDS_SALINITY":   {"relays": [4, 5, 6], "note": "Reject High-TDS Water via Drain (V5) + Inlet (V4) + Pump"},
        "FLOW_OR_TANK_FAULT":  {"relays": [], "note": "Emergency Safe Stop — All Valves & Pump OFF"},
    },
}

# --- Control & Edge ML ---
LOOP_INTERVAL_S = 0.5
STATE_DEBOUNCE_TICKS = 2
HTTP_PORT = int(os.getenv("AQUAPURE_HTTP_PORT", "8080"))
WS_PORT = int(os.getenv("AQUAPURE_WS_PORT", "8765"))

# --- Gemini Text & Optional Gemini Live Models ---
GEMINI_TEXT_MODELS = [
    os.getenv("GEMINI_ANALYSIS_MODEL", "gemini-2.5-flash"),
    "gemini-2.0-flash",
    "gemini-2.5-pro",
]
GEMINI_LIVE_MODELS = [
    os.getenv("GEMINI_LIVE_MODEL", "gemini-2.5-flash-native-audio-preview-12-2025"),
    "gemini-2.5-flash-native-audio-preview-09-2025",
]
GEMINI_VOICE_NAME = os.getenv("GEMINI_VOICE_NAME", "Puck")
GOOGLE_GENAI_API_VERSION = os.getenv("GOOGLE_GENAI_API_VERSION", "v1beta")

# --- Audio (Used ONLY when user explicitly enables Gemini Live Voice Mode) ---
AUDIO_IN_RATE = 16000
AUDIO_OUT_RATE = 24000
AUDIO_CHUNK_MS = 80
ECHO_COOLDOWN_S = 0.55


def load_api_key() -> str:
    if CONFIG_JSON_PATH.exists():
        try:
            saved = json.loads(CONFIG_JSON_PATH.read_text(encoding="utf-8"))
            k = str(saved.get("api_key") or "").strip()
            if k:
                return k
        except Exception:
            pass
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        key = os.getenv(env_name, "").strip()
        if key:
            return key
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    return ""


def load_automation_rules() -> dict:
    if RULES_JSON_PATH.exists():
        try:
            data = json.loads(RULES_JSON_PATH.read_text(encoding="utf-8"))
            # Merge missing keys safely
            merged = json.loads(json.dumps(DEFAULT_AUTOMATION_RULES))
            merged.update({k: v for k, v in data.items() if k != "state_map" and k != "relays_meta"})
            if isinstance(data.get("state_map"), dict):
                merged["state_map"].update(data["state_map"])
            if isinstance(data.get("relays_meta"), dict):
                rm = {}
                for k, v in data["relays_meta"].items():
                    rm[int(k)] = v
                for k, v in DEFAULT_RELAYS.items():
                    rm.setdefault(k, v)
                merged["relays_meta"] = rm
            return merged
        except Exception:
            pass
    return json.loads(json.dumps(DEFAULT_AUTOMATION_RULES))


def save_automation_rules(rules: dict) -> dict:
    # Normalize relay keys to strings for JSON storage
    out = json.loads(json.dumps(rules))
    if "relays_meta" in out:
        out["relays_meta"] = {str(k): v for k, v in out["relays_meta"].items()}
    RULES_JSON_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return load_automation_rules()
