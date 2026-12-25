"""HTTP Dashboard (:8080), Real-Time WebSocket (:8765), 6-Sheet Excel Export, PDF Report & AI Gallery."""
from __future__ import annotations

import asyncio
import csv
import io
import json
import math
import mimetypes
import shutil
import socket
import struct
import subprocess
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import config as cfg
import memory_store

try:
    import websockets
except Exception:
    websockets = None

try:
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
except Exception:
    openpyxl = None

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.image as mpimg
except Exception:
    plt = PdfPages = mpimg = None


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "raspberrypi.local"


def list_audio_devices_pactl() -> dict[str, Any]:
    sinks, sources = [], []
    def_sink, def_src = "", ""
    if shutil.which("pactl"):
        try:
            def_sink = subprocess.run(["pactl", "get-default-sink"], capture_output=True, text=True, timeout=2).stdout.strip()
            def_src = subprocess.run(["pactl", "get-default-source"], capture_output=True, text=True, timeout=2).stdout.strip()
            for ln in subprocess.run(["pactl", "list", "short", "sinks"], capture_output=True, text=True, timeout=2).stdout.splitlines():
                parts = ln.split("\t")
                if len(parts) >= 2 and parts[1].strip():
                    sinks.append(parts[1].strip())
            for ln in subprocess.run(["pactl", "list", "short", "sources"], capture_output=True, text=True, timeout=2).stdout.splitlines():
                parts = ln.split("\t")
                if len(parts) >= 2 and parts[1].strip() and ".monitor" not in parts[1]:
                    sources.append(parts[1].strip())
        except Exception:
            pass
    return {
        "pactl_available": bool(shutil.which("pactl")),
        "default_sink": def_sink,
        "default_source": def_src,
        "sinks": sinks,
        "sources": sources,
    }


def apply_default_audio_pactl(sink: str = "", source: str = "", play_test: bool = True) -> dict[str, Any]:
    if not shutil.which("pactl"):
        return {"ok": False, "error": "pactl not available on this host"}
    try:
        if sink:
            subprocess.run(["pactl", "set-default-sink", sink], check=True, timeout=3)
            subprocess.run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "0"], timeout=2)
            subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", "85%"], timeout=2)
        if source:
            subprocess.run(["pactl", "set-default-source", source], check=True, timeout=3)
            subprocess.run(["pactl", "set-source-mute", "@DEFAULT_SOURCE@", "0"], timeout=2)
        if play_test and sink and shutil.which("paplay"):
            rate = 24000
            buf = b"".join(struct.pack("<h", int(7000 * math.sin(2.0 * math.pi * 660.0 * i / rate))) for i in range(int(rate * 0.25)))
            subprocess.run(["paplay", "--raw", "--format=s16le", "--channels=1", f"--rate={rate}"], input=buf, timeout=4, check=False)
        return {"ok": True, **list_audio_devices_pactl()}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _read_csv_matrix(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"headers": [], "rows": []}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    return {"headers": rows[0], "rows": rows[1:]} if rows else {"headers": [], "rows": []}


def load_ai_reports_payload() -> dict[str, Any]:
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sp = cfg.REPORTS_DIR / "metrics_summary.json"
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    rep_txt_path = cfg.REPORTS_DIR / "classification_report.txt"
    rep_txt = rep_txt_path.read_text(encoding="utf-8") if rep_txt_path.exists() else ""
    images, files = [], []
    for p in sorted(cfg.REPORTS_DIR.iterdir()):
        if not p.is_file() or p.suffix == ".zip":
            continue
        info = {
            "name": p.name,
            "title": p.stem.replace("_", " ").title(),
            "size_kb": round(p.stat().st_size / 1024.0, 1),
            "url": f"/reports/{p.name}",
            "download_url": f"/reports/{p.name}?download=1",
            "ext": p.suffix.lower(),
        }
        files.append(info)
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            images.append(info)
    return {
        "summary": summary,
        "classification_report": rep_txt,
        "cm_multiclass": _read_csv_matrix(cfg.REPORTS_DIR / "confusion_matrix_multiclass.csv"),
        "cm_binary": _read_csv_matrix(cfg.REPORTS_DIR / "confusion_matrix_binary.csv"),
        "images": images,
        "files": files,
    }


def build_excel_report_bytes(engine: Any) -> bytes:
    if openpyxl is None:
        raise RuntimeError("openpyxl is not installed. Run: pip install openpyxl")
    wb = openpyxl.Workbook()
    hdr_fill = PatternFill("solid", fgColor="0F172A")
    hdr_font = Font(bold=True, color="FFFFFF", size=10)
    zebra_fill = PatternFill("solid", fgColor="F1F5F9")
    thin = Side(border_style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    def style_sheet(ws, headers, rows):
        ws.append(headers)
        for col_idx in range(1, len(headers) + 1):
            c = ws.cell(row=1, column=col_idx)
            c.fill = hdr_fill
            c.font = hdr_font
            c.alignment = Alignment(horizontal="center", vertical="center")
            c.border = border
        for r_idx, row in enumerate(rows, start=2):
            ws.append(row)
            for col_idx in range(1, len(headers) + 1):
                c = ws.cell(row=r_idx, column=col_idx)
                c.border = border
                if r_idx % 2 == 0:
                    c.fill = zebra_fill
        ws.freeze_panes = "A2"
        for col in ws.columns:
            max_len = max(len(str(cell.value or "")) for cell in col)
            ws.column_dimensions[col[0].column_letter].width = min(46, max(12, max_len + 3))

    ws1 = wb.active
    ws1.title = "Summary & AI"
    st = engine.latest_state or {}
    ms = engine.model_summary or {}
    mc = ms.get("metrics_multiclass", {})
    mb = ms.get("metrics_binary", {})
    summary_rows = [
        ["Generated At", datetime.now().isoformat(timespec="seconds")],
        ["System", cfg.BRAND_NAME],
        ["Active Mode", st.get("mode", "LIVE")],
        ["Current AI State", f"{st.get('state_name', '')} ({st.get('confidence_pct', 0)}%)"],
        ["High-Accuracy Lock", "ENGAGED" if st.get("high_accuracy_locked") else "STANDBY"],
        ["Model Type", ms.get("model_type", "Not trained yet")],
        ["Dataset Rows", ms.get("total_rows", 0)],
        ["6-Class Accuracy (%)", round(mc.get("accuracy", 0) * 100, 3) if mc else "N/A"],
        ["6-Class Macro F1", mc.get("macro_f1", "N/A")],
        ["6-Class Macro ROC-AUC", mc.get("macro_roc_auc", "N/A")],
        ["Binary Safety Accuracy (%)", round(mb.get("accuracy", 0) * 100, 3) if mb else "N/A"],
        ["Fast-Forest Latency (ms)", ms.get("fast_inference_ms", "N/A")],
    ]
    style_sheet(ws1, ["Metric", "Value"], summary_rows)

    ws2 = wb.create_sheet("Telemetry History")
    tel = memory_store.get_recent_telemetry(600)
    tel_hdrs = [
        "ID", "Timestamp", "Mode", "State", "Confidence", "HighAcc",
        "Temp (C)", "TDS In (V)", "TDS In (ppm)", "TDS Out (V)", "TDS Out (ppm)",
        "Rejection (%)", "Flow (Hz)", "Flow (L/m)", "Float Closed", "Est pH", "Bio-Risk", "Active Relays",
    ]
    tel_rows = [
        [
            r["id"], r["ts"], r["mode"], r["state_name"], round((r["confidence"] or 0) * 100, 2),
            "YES" if r["high_accuracy_locked"] else "NO",
            r["temp_c"], r["tds_before_v"], r["tds_before_ppm"], r["tds_after_v"], r["tds_after_ppm"],
            r["tds_rejection_pct"], r["flow_hz"], r["flow_lpm"], r["float_closed"],
            r["est_ph"], r["bio_risk_index"], r["active_relays_json"],
        ]
        for r in tel
    ]
    style_sheet(ws2, tel_hdrs, tel_rows)

    ws3 = wb.create_sheet("State Events")
    evts = memory_store.get_recent_events(300)
    style_sheet(
        ws3,
        ["ID", "Timestamp", "Previous State", "New State", "Confidence (%)", "Source", "Applied Relays", "Summary"],
        [[e["id"], e["ts"], e["prev_state"], e["new_state"], round((e["confidence"] or 0) * 100, 2),
          e["trigger_source"], e["applied_relays"], e["summary"]] for e in evts],
    )

    ws4 = wb.create_sheet("Relay Actions")
    ract = memory_store.get_recent_relay_actions(300)
    style_sheet(
        ws4,
        ["ID", "Timestamp", "Relay ID", "Relay Name", "Action", "Source", "Note"],
        [[a["id"], a["ts"], a["relay_id"], a["relay_name"], a["action"], a["source"], a["note"]] for a in ract],
    )

    ws5 = wb.create_sheet("Automation Map")
    smap = engine.rules.get("state_map", {})
    map_rows = [[sname, ", ".join(str(x) for x in cfg_o.get("relays", [])), cfg_o.get("note", "")]
                for sname, cfg_o in smap.items()]
    style_sheet(ws5, ["AI Water State", "Mapped Relay IDs", "Description / Action"], map_rows)

    ws6 = wb.create_sheet("Gemini AI Logs")
    msgs = memory_store.get_recent_ai_messages(150)
    style_sheet(
        ws6,
        ["ID", "Timestamp", "Role", "Message", "Executed Actions"],
        [[m["id"], m["ts"], m["role"], m["content"], json.dumps(m.get("actions", []), ensure_ascii=False)] for m in msgs],
    )

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def build_pdf_report_bytes(engine: Any) -> bytes:
    if plt is None or PdfPages is None:
        raise RuntimeError("matplotlib is not installed. Run: pip install matplotlib")
    buf = io.BytesIO()
    st = engine.latest_state or {}
    s = st.get("sensors", {})
    ms = engine.model_summary or {}
    mc = ms.get("metrics_multiclass", {})
    mb = ms.get("metrics_binary", {})
    db_sum = memory_store.get_dashboard_summary()

    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
        fig.patch.set_facecolor("#ffffff")
        ax = fig.add_axes([0.06, 0.05, 0.88, 0.90])
        ax.axis("off")

        ax.text(0.0, 0.97, "NEXTRONIC AQUAPURE AI — SYSTEM & AI PERFORMANCE REPORT",
                fontsize=14, fontweight="bold", color="#0f172a")
        ax.text(0.0, 0.94, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Platform: Raspberry Pi 3 Smart RO Plant",
                fontsize=9, color="#475569")
        ax.axhline(0.925, color="#0284c7", linewidth=2)

        kpi_lines = [
            f"Active Mode            : {st.get('mode', 'LIVE')}",
            f"Classified State       : {st.get('state_name', 'N/A')}  (Confidence: {st.get('confidence_pct', 0)}%)",
            f"High-Accuracy Lock     : {'ENGAGED' if st.get('high_accuracy_locked') else 'STANDBY'}",
            f"Temperature (DS18B20)  : {s.get('temp_c', 0)} C",
            f"TDS Before / After     : {s.get('tds_before_ppm', 0)} ppm -> {s.get('tds_after_ppm', 0)} ppm (Rejection: {s.get('tds_rejection_pct', 0)}%)",
            f"ADS1115 Voltages       : A0 = {s.get('tds_before_v', 0)} V  |  A1 = {s.get('tds_after_v', 0)} V",
            f"Flow Rate / Float      : {s.get('flow_lpm', 0)} L/min ({s.get('flow_hz', 0)} Hz)  |  Float: {'CLOSED' if s.get('float_closed') else 'OPEN'}",
            f"Estimated pH / BioRisk : pH {s.get('est_ph', 7.0)}  |  Bio-Risk Index: {s.get('bio_risk_index', 0)}/100",
            f"Active Relays          : {st.get('active_relays', [])}",
        ]
        ax.text(0.0, 0.89, "1. LIVE PLANT SNAPSHOT", fontsize=11, fontweight="bold", color="#0369a1")
        ax.text(0.01, 0.865, "\n".join(kpi_lines), fontsize=8.8, family="monospace", va="top", color="#1e293b",
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1"))

        ai_lines = [
            f"Model Architecture     : {ms.get('model_type', 'Run train_model.py to generate')}",
            f"Dataset Benchmark Size : {ms.get('total_rows', 0):,} rows (Train: {ms.get('train_rows', 0):,} / Test: {ms.get('test_rows', 0):,})",
            f"6-Class Accuracy       : {mc.get('accuracy', 0)*100:.2f}%   |   Macro F1: {mc.get('macro_f1', 0):.4f}   |   ROC-AUC: {mc.get('macro_roc_auc', 0):.4f}" if mc else "Model metrics unavailable — train model first.",
            f"Binary Safety Accuracy : {mb.get('accuracy', 0)*100:.2f}%   |   Brier Score: {mb.get('brier_score', 0):.5f}" if mb else "",
            f"Fast-Forest Latency    : {ms.get('fast_inference_ms', 'N/A')} ms / sample",
            f"Database Records       : {db_sum['total_telemetry']} telemetry | {db_sum['total_events']} state events | {db_sum['total_relay_actions']} relay actions",
        ]
        ax.text(0.0, 0.59, "2. AI MODEL BENCHMARK METRICS", fontsize=11, fontweight="bold", color="#0369a1")
        ax.text(0.01, 0.565, "\n".join(l for l in ai_lines if l), fontsize=8.8, family="monospace", va="top", color="#1e293b",
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#f0fdf4", edgecolor="#86efac"))

        ax.text(0.0, 0.36, "3. RECENT RECORDED STATE TRANSITIONS", fontsize=11, fontweight="bold", color="#0369a1")
        evts = db_sum.get("recent_events", [])[:10]
        evt_lines = [f"{e['ts']} | {e['prev_state']} -> {e['new_state']} ({round((e['confidence'] or 0)*100,1)}%) | Relays {e['applied_relays']}" for e in evts]
        if not evt_lines:
            evt_lines = ["No state transitions recorded yet."]
        ax.text(0.01, 0.335, "\n".join(evt_lines), fontsize=7.8, family="monospace", va="top", color="#334155",
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1"))

        pdf.savefig(fig)
        plt.close(fig)

        tel = list(reversed(memory_store.get_recent_telemetry(120)))
        if tel:
            fig, axes = plt.subplots(2, 1, figsize=(8.27, 11.0), dpi=140)
            xs = list(range(len(tel)))
            axes[0].plot(xs, [r["tds_before_ppm"] or 0 for r in tel], label="TDS Before (ppm)", color="#f59e0b", lw=2)
            axes[0].plot(xs, [r["tds_after_ppm"] or 0 for r in tel], label="TDS After (ppm)", color="#10b981", lw=2)
            axes[0].set_title("Recorded TDS Filtration Profile (Before vs After)", fontweight="bold")
            axes[0].set_ylabel("TDS (ppm)")
            axes[0].grid(True, alpha=0.3)
            axes[0].legend()

            dist = db_sum.get("state_distribution", {})
            if dist:
                axes[1].bar(list(dist.keys()), list(dist.values()), color="#0284c7")
                axes[1].set_title("Recorded Water Quality State Distribution", fontweight="bold")
                axes[1].set_ylabel("Samples")
                axes[1].tick_params(axis="x", rotation=22)
                axes[1].grid(True, alpha=0.3)
            fig.tight_layout(pad=2.2)
            pdf.savefig(fig)
            plt.close(fig)

        for img_name in [
            "03_confusion_matrix_multiclass.png",
            "04_confusion_matrix_binary.png",
            "07_roc_and_probability_calibration.png",
            "08_feature_importance_and_correlation.png",
        ]:
            img_path = cfg.REPORTS_DIR / img_name
            if img_path.exists():
                fig = plt.figure(figsize=(11.0, 6.4), dpi=140)
                ax = fig.add_axes([0.02, 0.02, 0.96, 0.94])
                ax.imshow(mpimg.imread(str(img_path)))
                ax.axis("off")
                pdf.savefig(fig)
                plt.close(fig)

    return buf.getvalue()


class AquaPureWebPlatform:
    def __init__(self, engine: Any, http_port: int = cfg.HTTP_PORT, ws_port: int = cfg.WS_PORT):
        self.engine = engine
        self.http_port = http_port
        self.ws_port = ws_port
        self._http_server: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._ws_thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._job_lock = threading.Lock()
        self.job_status: dict[str, Any] = {"running": False, "name": "", "log": "", "ok": None}

    def _run_background_script(self, job_name: str, script_name: str, extra_args: list[str] | None = None) -> dict[str, Any]:
        with self._job_lock:
            if self.job_status["running"]:
                return {"ok": False, "error": f"Job already running: {self.job_status['name']}"}
            self.job_status = {"running": True, "name": job_name, "log": f"Starting {script_name}...\n", "ok": None}

        def worker():
            cmd = [sys.executable, str(cfg.BASE_DIR / script_name)] + (extra_args or [])
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(cfg.BASE_DIR))
                lines = []
                for ln in proc.stdout:
                    lines.append(ln)
                    with self._job_lock:
                        self.job_status["log"] = "".join(lines[-80:])
                rc = proc.wait()
                if rc == 0 and script_name == "train_model.py":
                    self.engine.reload_model()
                with self._job_lock:
                    self.job_status["running"] = False
                    self.job_status["ok"] = (rc == 0)
                    self.job_status["log"] += f"\n[EXIT CODE {rc}]\n"
            except Exception as exc:
                with self._job_lock:
                    self.job_status["running"] = False
                    self.job_status["ok"] = False
                    self.job_status["log"] += f"\n[ERROR] {exc}\n"

        threading.Thread(target=worker, daemon=True).start()
        return {"ok": True, "started": job_name}

    def start(self) -> None:
        platform = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _send_json(self, obj: Any, status: int = 200) -> None:
                data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def _send_bytes(self, data: bytes, ctype: str, download_name: str | None = None) -> None:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                if download_name:
                    self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
                self.end_headers()
                self.wfile.write(data)

            def _read_json(self) -> dict[str, Any]:
                n = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(n) if n > 0 else b"{}"
                return json.loads(raw.decode("utf-8") or "{}")

            def do_GET(self):
                parsed = urlparse(self.path)
                path = parsed.path
                qs = parse_qs(parsed.query)

                if path in ("/", "/index.html"):
                    html = (cfg.BASE_DIR / "index.html").read_bytes()
                    return self._send_bytes(html, "text/html; charset=utf-8")

                if path == "/api/state":
                    return self._send_json({
                        "state": platform.engine.latest_state,
                        "history": list(platform.engine.history),
                        "job": platform.job_status,
                        "ws_port": platform.ws_port,
                        "lan_ip": get_lan_ip(),
                    })

                if path == "/api/memory":
                    return self._send_json({
                        "summary": memory_store.get_dashboard_summary(),
                        "telemetry": memory_store.get_recent_telemetry(100),
                    })

                if path == "/api/reports":
                    return self._send_json({**load_ai_reports_payload(), "job": platform.job_status})

                if path == "/api/audio/devices":
                    return self._send_json(list_audio_devices_pactl())

                if path == "/api/export/excel":
                    try:
                        data = build_excel_report_bytes(platform.engine)
                        fname = f"AquaPure_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
                        return self._send_bytes(
                            data,
                            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            download_name=fname,
                        )
                    except Exception as exc:
                        return self._send_json({"ok": False, "error": str(exc)}, 500)

                if path == "/api/export/pdf":
                    try:
                        data = build_pdf_report_bytes(platform.engine)
                        fname = f"AquaPure_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
                        return self._send_bytes(data, "application/pdf", download_name=fname)
                    except Exception as exc:
                        return self._send_json({"ok": False, "error": str(exc)}, 500)

                if path.startswith("/reports/"):
                    fname = Path(path.replace("/reports/", "")).name
                    fpath = cfg.REPORTS_DIR / fname
                    if not fpath.exists() or not fpath.is_file():
                        return self._send_json({"error": "Not found"}, 404)
                    ctype = mimetypes.guess_type(str(fpath))[0] or "application/octet-stream"
                    dl = fname if qs.get("download") == ["1"] else None
                    return self._send_bytes(fpath.read_bytes(), ctype, download_name=dl)

                return self._send_json({"error": "Route not found"}, 404)

            def do_POST(self):
                path = urlparse(self.path).path
                try:
                    body = self._read_json()
                except Exception:
                    return self._send_json({"ok": False, "error": "Invalid JSON body"}, 400)

                if path == "/api/command":
                    cmd = str(body.get("cmd", "")).strip().lower()
                    if cmd == "set_relay":
                        return self._send_json(platform.engine.control_relay(int(body["relay_id"]), bool(body["on"])))
                    if cmd == "all_off":
                        return self._send_json(platform.engine.all_relays_off())
                    if cmd == "set_mode_live":
                        return self._send_json(platform.engine.set_mode_live())
                    if cmd == "set_sim_state":
                        return self._send_json(platform.engine.set_sim_state(int(body["state_id"]), bool(body.get("auto_apply", False))))
                    if cmd == "set_manual_lab":
                        return self._send_json(platform.engine.set_manual_lab(body.get("values", {})))
                    if cmd == "high_accuracy":
                        lock_val = body.get("lock", None)
                        return self._send_json(platform.engine.trigger_high_accuracy(lock=lock_val))
                    if cmd == "execute_state_map":
                        return self._send_json(platform.engine.execute_state_map_now(str(body.get("state_name", ""))))
                    if cmd == "clear_history":
                        memory_store.clear_history()
                        return self._send_json({"ok": True})
                    if cmd == "generate_dataset":
                        per_cls = str(int(body.get("per_class", 50000)))
                        return self._send_json(platform._run_background_script("Generate 300k Dataset", "generate_dataset.py", ["--per-class", per_cls]))
                    if cmd == "train_model":
                        return self._send_json(platform._run_background_script("Train AI + 9 Charts", "train_model.py"))
                    if cmd == "toggle_gemini_live":
                        cb = platform.engine._voice_toggle_cb
                        if cb is None:
                            return self._send_json({"ok": False, "error": "Gemini Live controller unavailable in this launcher."})
                        enable = bool(body.get("enable", not platform.engine.voice_live_active))
                        return self._send_json(cb(enable))
                    return self._send_json({"ok": False, "error": f"Unknown cmd: {cmd}"}, 400)

                if path == "/api/rules":
                    return self._send_json(platform.engine.update_rules(body))

                if path == "/api/ai/chat":
                    msg = str(body.get("message", ""))
                    return self._send_json(platform.engine.ask_gemini_orchestrator(msg))

                if path == "/api/config":
                    existing = {}
                    if cfg.CONFIG_JSON_PATH.exists():
                        try:
                            existing = json.loads(cfg.CONFIG_JSON_PATH.read_text(encoding="utf-8"))
                        except Exception:
                            existing = {}
                    for k in ("api_key", "pulses_per_liter", "active_low"):
                        if k in body and body[k] is not None and body[k] != "":
                            existing[k] = body[k]
                    cfg.CONFIG_JSON_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")
                    if "pulses_per_liter" in existing:
                        platform.engine.pulses_per_liter = float(existing["pulses_per_liter"])
                    if "active_low" in existing:
                        platform.engine.active_low = bool(existing["active_low"])
                        platform.engine.hw.reconfigure_relays(platform.engine.rules["relays_meta"], active_low=platform.engine.active_low)
                    platform.engine._tick()
                    return self._send_json({"ok": True, "gemini_configured": bool(cfg.load_api_key())})

                if path == "/api/audio/default":
                    return self._send_json(apply_default_audio_pactl(
                        sink=str(body.get("sink", "")),
                        source=str(body.get("source", "")),
                        play_test=bool(body.get("play_test", True)),
                    ))

                return self._send_json({"ok": False, "error": "POST route not found"}, 404)

        self._http_server = ThreadingHTTPServer(("0.0.0.0", self.http_port), Handler)
        self._http_thread = threading.Thread(target=self._http_server.serve_forever, name="AquaPureHTTP", daemon=True)
        self._http_thread.start()

        if websockets is not None:
            self._ws_thread = threading.Thread(target=self._run_ws_thread, name="AquaPureWS", daemon=True)
            self._ws_thread.start()

    def _run_ws_thread(self) -> None:
        async def _ws_main():
            clients = set()

            async def handler(ws):
                clients.add(ws)
                try:
                    await ws.send(json.dumps({
                        "state": self.engine.latest_state,
                        "history": list(self.engine.history),
                        "job": self.job_status,
                    }, ensure_ascii=False))
                    async for _ in ws:
                        pass
                except Exception:
                    pass
                finally:
                    clients.discard(ws)

            async def broadcaster():
                while not self._stop_evt.is_set():
                    if clients:
                        payload = json.dumps({
                            "state": self.engine.latest_state,
                            "history": list(self.engine.history),
                            "job": self.job_status,
                        }, ensure_ascii=False)
                        dead = []
                        for c in list(clients):
                            try:
                                await c.send(payload)
                            except Exception:
                                dead.append(c)
                        for c in dead:
                            clients.discard(c)
                    await asyncio.sleep(0.5)

            async with websockets.serve(handler, "0.0.0.0", self.ws_port):
                await broadcaster()

        try:
            asyncio.run(_ws_main())
        except Exception:
            pass

    def stop(self) -> None:
        self._stop_evt.set()
        if self._http_server:
            try:
                self._http_server.shutdown()
                self._http_server.server_close()
            except Exception:
                pass
