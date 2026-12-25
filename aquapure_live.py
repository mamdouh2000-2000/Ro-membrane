"""Main Runner for Nextronic AquaPure AI on Raspberry Pi 3.

Runs cleanly with ZERO audio hardware required by default (--voice-mode off).
Gemini Live Voice Assistant can be toggled ON/OFF anytime from the Web Dashboard
when a USB microphone & speaker are plugged in at the exhibition!
"""
from __future__ import annotations

import argparse
import asyncio
import queue
import shutil
import signal
import subprocess
import threading
import time
from typing import Any

import numpy as np

import config as cfg
from aquapure_web import AquaPureWebPlatform, get_lan_ip
from core_engine import AquaPureEngine

try:
    import sounddevice as sd
except Exception:
    sd = None

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = types = None


class OptionalGeminiLiveBridge:
    """Starts/stops Gemini Live audio session on demand from Web UI or CLI without crashing headless Pi."""

    def __init__(self, engine: AquaPureEngine):
        self.engine = engine
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    def toggle(self, enable: bool) -> dict[str, Any]:
        with self._lock:
            if not enable:
                self.stop()
                return {"ok": True, "voice_live_active": False, "status": "standby"}
            if self._thread and self._thread.is_alive():
                return {"ok": True, "voice_live_active": True, "status": self.engine.voice_live_status}
            api_key = cfg.load_api_key()
            if not api_key:
                return {"ok": False, "error": "GEMINI_API_KEY not configured. Add it in Gemini AI tab first."}
            if genai is None:
                return {"ok": False, "error": "google-genai package not installed."}
            if sd is None:
                return {"ok": False, "error": "sounddevice not installed or PortAudio missing (plug mic & install sounddevice)."}

            self._stop_evt.clear()
            self.engine.voice_live_active = True
            self.engine.voice_live_status = "connecting"
            self._thread = threading.Thread(target=self._run_thread, daemon=True)
            self._thread.start()
            return {"ok": True, "voice_live_active": True, "status": "connecting"}

    def stop(self) -> None:
        self._stop_evt.set()
        self.engine.voice_live_active = False
        self.engine.voice_live_status = "standby"

    def _run_thread(self) -> None:
        try:
            asyncio.run(self._live_session())
        except Exception as exc:
            self.engine.voice_live_status = f"error: {exc}"
        finally:
            self.engine.voice_live_active = False
            if self.engine.voice_live_status == "connected":
                self.engine.voice_live_status = "standby"

    def _build_tools(self):
        return [
            types.Tool(function_declarations=[
                types.FunctionDeclaration(
                    name="get_water_status",
                    description="Get real-time RO water purification sensors, AI state, confidence, and relay status.",
                    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
                ),
                types.FunctionDeclaration(
                    name="simulate_water_state",
                    description="Switch to a simulated water state (0=PURE, 1=ACID, 2=BASE, 3=MICROBIAL, 4=HIGH_TDS, 5=FAULT).",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={"state_id": types.Schema(type=types.Type.INTEGER)},
                        required=["state_id"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="trigger_high_accuracy",
                    description="Lock High-Accuracy AI mode and execute mapped valves and pump.",
                    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
                ),
                types.FunctionDeclaration(
                    name="emergency_stop",
                    description="Immediately turn OFF all valves and main pump.",
                    parameters=types.Schema(type=types.Type.OBJECT, properties={}),
                ),
            ])
        ]

    async def _live_session(self) -> None:
        api_key = cfg.load_api_key()
        client = genai.Client(api_key=api_key, http_options={"api_version": cfg.GOOGLE_GENAI_API_VERSION})
        sys_inst = (
            f"You are {cfg.BRAND_NAME} Voice Assistant running on a Raspberry Pi 3 RO Water Purification Plant. "
            "Respond naturally in Egyptian Arabic or English matching the speaker. "
            "Use tools to report live sensor readings, trigger simulations, engage High-Accuracy mode, or stop all valves."
        )
        mic_q: queue.Queue[bytes] = queue.Queue(maxsize=20)
        spk_proc = None
        if shutil.which("paplay"):
            spk_proc = subprocess.Popen(
                ["paplay", "--raw", "--format=s16le", "--channels=1", f"--rate={cfg.AUDIO_OUT_RATE}"],
                stdin=subprocess.PIPE,
            )

        def mic_cb(indata, frames, time_info, status):
            if self._stop_evt.is_set():
                return
            pcm = (np.clip(indata[:, 0], -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            if mic_q.full():
                try:
                    mic_q.get_nowait()
                except queue.Empty:
                    pass
            mic_q.put_nowait(pcm)

        live_cfg = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=types.Content(parts=[types.Part(text=sys_inst)]),
            tools=self._build_tools(),
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=cfg.GEMINI_VOICE_NAME)
                )
            ),
        )

        last_err = None
        for model_name in cfg.GEMINI_LIVE_MODELS:
            if self._stop_evt.is_set():
                break
            try:
                with sd.InputStream(samplerate=cfg.AUDIO_IN_RATE, channels=1, dtype="float32",
                                    blocksize=int(cfg.AUDIO_IN_RATE * cfg.AUDIO_CHUNK_MS / 1000), callback=mic_cb):
                    async with client.aio.live.connect(model=model_name, config=live_cfg) as session:
                        self.engine.voice_live_status = f"live ({model_name})"

                        async def sender():
                            while not self._stop_evt.is_set():
                                try:
                                    chunk = mic_q.get(timeout=0.1)
                                    await session.send_realtime_input(
                                        audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={cfg.AUDIO_IN_RATE}")
                                    )
                                except queue.Empty:
                                    await asyncio.sleep(0.02)

                        async def receiver():
                            async for msg in session.receive():
                                if self._stop_evt.is_set():
                                    break
                                sc = getattr(msg, "server_content", None)
                                if sc and getattr(sc, "model_turn", None):
                                    for part in sc.model_turn.parts:
                                        if getattr(part, "inline_data", None) and part.inline_data.data:
                                            if spk_proc and spk_proc.stdin:
                                                try:
                                                    spk_proc.stdin.write(part.inline_data.data)
                                                    spk_proc.stdin.flush()
                                                except Exception:
                                                    pass
                                tc = getattr(msg, "tool_call", None)
                                if tc and getattr(tc, "function_calls", None):
                                    resps = []
                                    for fc in tc.function_calls:
                                        fname = fc.name
                                        args = dict(fc.args or {})
                                        if fname == "get_water_status":
                                            out = self.engine.latest_state
                                        elif fname == "simulate_water_state":
                                            out = self.engine.set_sim_state(int(args.get("state_id", 0)), auto_apply=True)
                                        elif fname == "trigger_high_accuracy":
                                            out = self.engine.trigger_high_accuracy(lock=True)
                                        elif fname == "emergency_stop":
                                            out = self.engine.all_relays_off(source="gemini_live")
                                        else:
                                            out = {"ok": False}
                                        resps.append(types.FunctionResponse(id=fc.id, name=fname, response={"result": out}))
                                    await session.send_tool_response(function_responses=resps)

                        t_send = asyncio.create_task(sender())
                        t_recv = asyncio.create_task(receiver())
                        await asyncio.wait([t_send, t_recv], return_when=asyncio.FIRST_COMPLETED)
                        t_send.cancel()
                        t_recv.cancel()
                        return
            except Exception as exc:
                last_err = exc
                continue
        if spk_proc:
            try:
                spk_proc.terminate()
            except Exception:
                pass
        if last_err:
            raise last_err


def main() -> None:
    ap = argparse.ArgumentParser(description="Nextronic AquaPure AI — Smart RO Water Purification Platform")
    ap.add_argument("--http-port", type=int, default=cfg.HTTP_PORT)
    ap.add_argument("--ws-port", type=int, default=cfg.WS_PORT)
    ap.add_argument("--voice-mode", choices=["off", "live"], default="off", help="Default is off (Web + Text AI only)")
    args = ap.parse_args()

    engine = AquaPureEngine()
    live_bridge = OptionalGeminiLiveBridge(engine)
    engine._voice_toggle_cb = live_bridge.toggle

    web = AquaPureWebPlatform(engine, http_port=args.http_port, ws_port=args.ws_port)
    engine.start()
    web.start()

    ip = get_lan_ip()
    print("\n============================================================")
    print(f"  {cfg.BRAND_NAME} AI Platform RUNNING")
    print(f"  Dashboard : http://{ip}:{args.http_port}/")
    print(f"  Local URL : http://127.0.0.1:{args.http_port}/")
    print(f"  WebSocket : ws://{ip}:{args.ws_port}/")
    print(f"  AI Model  : {'LOADED (Fast-Forest)' if engine.model_loaded else 'NOT TRAINED YET (run train_model.py)'}")
    print(f"  Gemini AI : {'CONFIGURED' if cfg.load_api_key() else 'OFFLINE FALLBACK (set GEMINI_API_KEY in Web UI)'}")
    print(f"  Live Voice: {args.voice_mode.upper()} (toggle anytime from dashboard)")
    print("============================================================\n")

    if args.voice_mode == "live":
        print("[VOICE] Starting Gemini Live session...")
        print(live_bridge.toggle(True))

    stop_flag = False

    def _sig(signum, frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    try:
        while not stop_flag:
            time.sleep(0.5)
    finally:
        print("\n[SHUTDOWN] Stopping AquaPure safely and turning all relays OFF...")
        live_bridge.stop()
        web.stop()
        engine.stop()
        print("[SHUTDOWN] Complete.")



def _push_tunnel_to_github(url: str):
    import base64, json, os, urllib.request
    from pathlib import Path
    repo = os.getenv("GITHUB_REPO", "").strip()
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if (not repo or not token) and Path(".env").exists():
        for line in Path(".env").read_text(encoding="utf-8").splitlines():
            if line.startswith("GITHUB_REPO="): repo = line.split("=",1)[1].strip().strip('"')
            elif line.startswith("GITHUB_TOKEN="): token = line.split("=",1)[1].strip().strip('"')
    if not repo or not token:
        return
    try:
        api = f"https://api.github.com/repos/{repo}/contents/tunnel.json"
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "User-Agent": "nextronic-pi", "Content-Type": "application/json"}
        sha = None
        try:
            with urllib.request.urlopen(urllib.request.Request(api, headers=headers), timeout=8) as r:
                sha = json.loads(r.read().decode()).get("sha")
        except Exception:
            pass
        body = {"message": "Auto-update Pi tunnel URL", "content": base64.b64encode(json.dumps({"url": url}).encode()).decode()}
        if sha: body["sha"] = sha
        req = urllib.request.Request(api, data=json.dumps(body).encode(), headers=headers, method="PUT")
        with urllib.request.urlopen(req, timeout=10):
            print(f"[GITHUB] Live URL -> https://{repo.split('/')[0]}.github.io/{repo.split('/')[1]}/", flush=True)
    except Exception as exc:
        print(f"[GITHUB WARN] {exc}", flush=True)

def _auto_start_cloudflare(port: int = 8080):
    import atexit, re, shutil, subprocess, threading
    if not shutil.which("cloudflared"):
        return
    try:
        proc = subprocess.Popen(
            ["cloudflared", "tunnel", "--protocol", "http2", "--url", f"http://localhost:{port}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        atexit.register(lambda: proc.terminate() if proc.poll() is None else None)
        def _watch():
            for line in proc.stdout:
                m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
                if m:
                    print(f"\n[CLOUD] Public HTTPS Dashboard: {m.group(0)}\n", flush=True)
                    _push_tunnel_to_github(m.group(0))
                    break
        threading.Thread(target=_watch, daemon=True).start()
    except Exception:
        pass

if __name__ == "__main__":
    _auto_start_cloudflare(8080)
    main()
