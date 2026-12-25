"""Train 6-State AquaPure Water AI Classifier + Compiled Fast-Forest + 9 Poster-Ready Charts.

Runs cleanly on Raspberry Pi 3 (memory-bounded) and produces:
  - models/aquapure_model.joblib
  - models/fast_forest.py  (sub-0.3ms pure-Python compiled inference)
  - reports/metrics_summary.json
  - reports/classification_report.txt
  - reports/confusion_matrix_multiclass.csv & confusion_matrix_binary.csv
  - 9 High-DPI PNG charts (01..09) viewable & downloadable from the Web Dashboard
"""
from __future__ import annotations

import csv
import importlib.util
import inspect
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, auc, brier_score_loss, classification_report,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

import config as cfg

CLASSES = [s["state_id"] for s in cfg.STATE_DEFS]
CLASS_NAMES = [s["state_name"] for s in cfg.STATE_DEFS]
SHORT = [s["short_name"] for s in cfg.STATE_DEFS]
COLORS = [s["color"] for s in cfg.STATE_DEFS]

MODEL_FEATS = [
    "temp_c",
    "tds_before_ppm",
    "tds_after_ppm",
    "tds_rejection_pct",
    "tds_delta_ppm",
    "flow_lpm",
    "float_closed",
    "est_ph",
    "bio_risk_index",
]

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#f8fafc",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.alpha": 0.28,
    "font.size": 9,
})


def compile_fast_forest_source(clf: RandomForestClassifier, n_classes: int = 6) -> str:
    """Compile exact trained RandomForest trees into native Python if/else bytecode (<0.25 ms)."""
    inv = 1.0 / len(clf.estimators_)
    acc_vars = ",".join(f"t{i}" for i in range(n_classes))
    lines = ["def fast_predict_proba(x):", f"    {acc_vars}=" + "0.0," * (n_classes - 1) + "0.0"]
    for est in clf.estimators_:
        tr = est.tree_
        left, right, feat, thr = tr.children_left, tr.children_right, tr.feature, tr.threshold
        raw_v = tr.value[:, 0, :]

        def emit(node: int, indent: int) -> None:
            sp = "    " * indent
            l_id = int(left[node])
            if l_id == -1:
                row = raw_v[node]
                s = float(np.sum(row))
                if s <= 0.0:
                    lines.append(f"{sp}pass")
                    return
                assigns = [f"t{ci}+={float(v / s):.6f}" for ci, v in enumerate(row) if v > 0.0]
                lines.append(f"{sp}" + "; ".join(assigns))
                return
            lines.append(f"{sp}if x[{int(feat[node])}] <= {float(thr[node]):.7g}:")
            emit(l_id, indent + 1)
            lines.append(f"{sp}else:")
            emit(int(right[node]), indent + 1)

        emit(0, 1)
    ret_expr = ", ".join(f"t{i}*{inv:.8f}" for i in range(n_classes))
    lines.append(f"    return ({ret_expr})")
    return "\n".join(lines) + "\n"


def load_data():
    syn_x, syn_y = [], []
    real_x, real_y = [], []
    with cfg.DATASET_CSV_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        hdr = next(rd)
        c = {k: i for i, k in enumerate(hdr)}
        i_src, i_sid = c["data_source"], c["state_id"]
        i_mod = [c[k] for k in MODEL_FEATS]
        for r in rd:
            try:
                src = r[i_src]
                sid = int(r[i_sid])
                xm = [float(r[i]) for i in i_mod]
            except (ValueError, IndexError):
                continue
            if src == "synthetic":
                syn_x.append(xm)
                syn_y.append(sid)
            else:
                real_x.append(xm)
                real_y.append(sid)
    return (
        np.asarray(syn_x, dtype=np.float32),
        np.asarray(syn_y, dtype=np.int8),
        np.asarray(real_x, dtype=np.float32),
        np.asarray(real_y, dtype=np.int8),
    )


def save_cm_csv(cm: np.ndarray, labels: list[str], out_path: Path) -> None:
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Actual \\ Predicted"] + labels)
        for lbl, row in zip(labels, cm):
            w.writerow([lbl] + [int(v) for v in row])


def plot_cm_pair(cm: np.ndarray, labels: list[str], title: str, out_path: Path) -> None:
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)
    for ax, mat, fmt, sub, vmax in [
        (axes[0], cm, "{:,.0f}", "Sample Counts", max(1, cm.max())),
        (axes[1], cm_norm * 100.0, "{:.1f}%", "Normalized Recall (%)", 100.0),
    ]:
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=28, ha="right", fontweight="bold")
        ax.set_yticklabels(labels, fontweight="bold")
        ax.set_xlabel("Predicted State")
        ax.set_ylabel("True State")
        ax.set_title(sub, fontweight="bold")
        ax.grid(False)
        thresh = vmax * 0.55
        for i in range(len(labels)):
            for j in range(len(labels)):
                val = mat[i, j]
                txt = fmt.format(val)
                ax.text(j, i, txt, ha="center", va="center",
                        color="white" if val > thresh else "#0f172a", fontsize=8.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    if not cfg.DATASET_CSV_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {cfg.DATASET_CSV_PATH}. Run generate_dataset.py first.")

    print("[1/5] Loading dataset...")
    X, y, X_real, y_real = load_data()
    print(f"      Synthetic rows: {len(y):,} | Real holdout rows: {len(y_real):,}")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    print("[2/5] Training Pi-3 optimized RandomForestClassifier (70 trees, depth=10)...")
    clf = RandomForestClassifier(
        n_estimators=70,
        max_depth=10,
        min_samples_leaf=20,
        max_features="sqrt",
        n_jobs=2,
        random_state=42,
    )
    clf.fit(X_tr, y_tr)

    print("[3/5] Evaluating model & compiling Fast-Forest bytecode...")
    probs = clf.predict_proba(X_te)
    preds = np.argmax(probs, axis=1)

    acc = float(accuracy_score(y_te, preds))
    macro_f1 = float(f1_score(y_te, preds, average="macro"))
    weighted_f1 = float(f1_score(y_te, preds, average="weighted"))
    macro_prec = float(precision_score(y_te, preds, average="macro"))
    macro_rec = float(recall_score(y_te, preds, average="macro"))
    val_ll = float(log_loss(y_te, probs, labels=CLASSES))
    y_te_bin = label_binarize(y_te, classes=CLASSES)
    macro_auc = float(roc_auc_score(y_te_bin, probs, average="macro", multi_class="ovr"))

    # Binary Safety Evaluation: 0 = PURE_OPTIMAL, 1 = ACTION_NEEDED (states 1..5)
    y_bin_true = (y_te > 0).astype(np.int8)
    y_bin_prob = 1.0 - probs[:, 0]
    y_bin_pred = (y_bin_prob >= 0.5).astype(np.int8)
    b_acc = float(accuracy_score(y_bin_true, y_bin_pred))
    b_prec = float(precision_score(y_bin_true, y_bin_pred))
    b_rec = float(recall_score(y_bin_true, y_bin_pred))
    b_f1 = float(f1_score(y_bin_true, y_bin_pred))
    b_macro_f1 = float(f1_score(y_bin_true, y_bin_pred, average="macro"))
    brier = float(brier_score_loss(y_bin_true, y_bin_prob))

    cm_multi = confusion_matrix(y_te, preds, labels=CLASSES)
    cm_bin = confusion_matrix(y_bin_true, y_bin_pred, labels=[0, 1])

    # Compile Fast-Forest
    ff_path = cfg.MODELS_DIR / "fast_forest.py"
    ff_path.write_text(compile_fast_forest_source(clf, n_classes=len(CLASSES)), encoding="utf-8")

    # Benchmark latencies
    spec = importlib.util.spec_from_file_location("fast_forest", str(ff_path))
    ff_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ff_mod)
    sample_list = [tuple(float(v) for v in X_te[i]) for i in range(min(400, len(X_te)))]
    t_ff = time.perf_counter()
    for sx in sample_list:
        ff_mod.fast_predict_proba(sx)
    fast_latency_ms = round(((time.perf_counter() - t_ff) / len(sample_list)) * 1000.0, 4)

    t_sk = time.perf_counter()
    for i in range(min(80, len(X_te))):
        clf.predict_proba(X_te[i:i + 1])
    sk_latency_ms = round(((time.perf_counter() - t_sk) / min(80, len(X_te))) * 1000.0, 3)

    # Real holdout evaluation if present
    real_summary = {"samples": int(len(y_real)), "accuracy": None}
    if len(y_real) >= 5:
        r_preds = clf.predict(X_real)
        real_summary["accuracy"] = round(float(accuracy_score(y_real, r_preds)), 5)

    print("[4/5] Generating 9 High-DPI Poster Evaluation Charts...")
    save_cm_csv(cm_multi, SHORT, cfg.REPORTS_DIR / "confusion_matrix_multiclass.csv")
    save_cm_csv(cm_bin, ["SAFE_PURE", "ACTION_NEEDED"], cfg.REPORTS_DIR / "confusion_matrix_binary.csv")

    # Chart 01: Sensor Distributions Overview (6 core sensors)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), dpi=180)
    plot_cols = [
        (0, "Temperature (°C)"), (1, "TDS Before (ppm)"), (2, "TDS After (ppm)"),
        (3, "TDS Rejection (%)"), (5, "Flow Rate (L/min)"), (7, "Estimated pH"),
    ]
    sub_idx = np.random.default_rng(7).choice(len(X_te), size=min(12000, len(X_te)), replace=False)
    Xs, ys = X_te[sub_idx], y_te[sub_idx]
    for ax, (ci, title) in zip(axes.flat, plot_cols):
        for sid in CLASSES:
            vals = Xs[ys == sid, ci]
            ax.hist(vals, bins=32, alpha=0.45, density=True, color=COLORS[sid], label=SHORT[sid])
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Density")
    axes[0, 0].legend(fontsize=7.5, ncol=2)
    fig.suptitle("01 — Sensor Feature Distributions Across 6 Water States", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(cfg.REPORTS_DIR / "01_sensor_distributions_by_state.png")
    plt.close(fig)

    # Chart 02: State Operating Envelopes (Boxplots — version-safe across matplotlib 3.5..3.10+)
    bp_sig = inspect.signature(plt.Axes.boxplot)
    lbl_kw = "tick_labels" if "tick_labels" in bp_sig.parameters else "labels"
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.5), dpi=180)
    env_cols = [(2, "TDS After (ppm)"), (7, "Estimated pH"), (8, "Bio-Risk Index (0–100)"), (5, "Flow Rate (L/min)")]
    for ax, (ci, title) in zip(axes.flat, env_cols):
        data_by_cls = [Xs[ys == sid, ci] for sid in CLASSES]
        bp = ax.boxplot(data_by_cls, **{lbl_kw: SHORT, "patch_artist": True, "showfliers": False})
        for patch, col in zip(bp["boxes"], COLORS):
            patch.set_facecolor(col)
            patch.set_alpha(0.65)
        ax.set_title(title, fontweight="bold")
        ax.tick_params(axis="x", rotation=18)
    fig.suptitle("02 — Operating Envelopes by Water Quality State", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(cfg.REPORTS_DIR / "02_state_operating_ranges.png")
    plt.close(fig)

    # Chart 03: 6-Class Confusion Matrix
    plot_cm_pair(
        cm_multi, SHORT,
        f"03 — 6-State Water Classifier Confusion Matrix (Acc: {acc * 100:.2f}%)",
        cfg.REPORTS_DIR / "03_confusion_matrix_multiclass.png",
    )

    # Chart 04: Binary Safety Confusion Matrix
    plot_cm_pair(
        cm_bin, ["SAFE_PURE", "ACTION_NEEDED"],
        f"04 — Binary Safety Gate Confusion Matrix (Acc: {b_acc * 100:.2f}%)",
        cfg.REPORTS_DIR / "04_confusion_matrix_binary.png",
    )

    # Chart 05: Per-Class Precision, Recall, F1
    rep_dict = classification_report(y_te, preds, target_names=SHORT, output_dict=True, zero_division=0)
    precs = [rep_dict[s]["precision"] * 100 for s in SHORT]
    recs = [rep_dict[s]["recall"] * 100 for s in SHORT]
    f1s = [rep_dict[s]["f1-score"] * 100 for s in SHORT]
    x_pos = np.arange(len(SHORT))
    w = 0.25
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=180)
    ax.bar(x_pos - w, precs, w, label="Precision (%)", color="#38bdf8")
    ax.bar(x_pos, recs, w, label="Recall (%)", color="#10b981")
    ax.bar(x_pos + w, f1s, w, label="F1-Score (%)", color="#a78bfa")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(SHORT, fontweight="bold")
    ax.set_ylim(max(0, min(precs + recs + f1s) - 6), 101.5)
    ax.set_ylabel("Score (%)")
    ax.set_title("05 — Per-State Precision, Recall & F1-Score", fontsize=13, fontweight="bold")
    ax.legend()
    for i in range(len(SHORT)):
        ax.text(i + w, f1s[i] + 0.25, f"{f1s[i]:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(cfg.REPORTS_DIR / "05_per_class_precision_recall_f1.png")
    plt.close(fig)

    # Chart 06: Learning Curve (Ensemble Size vs Macro F1 & Log-Loss)
    tree_steps = [5, 10, 20, 35, 50, 70]
    f1_curve, ll_curve = [], []
    sub_te = min(15000, len(X_te))
    X_sub_te, y_sub_te = X_te[:sub_te], y_te[:sub_te]
    cum_p = np.zeros((sub_te, len(CLASSES)), dtype=np.float64)
    prev_t = 0
    for nt in tree_steps:
        for est in clf.estimators_[prev_t:nt]:
            cum_p += est.predict_proba(X_sub_te)
        prev_t = nt
        avg_p = cum_p / nt
        f1_curve.append(f1_score(y_sub_te, np.argmax(avg_p, axis=1), average="macro") * 100.0)
        ll_curve.append(log_loss(y_sub_te, avg_p, labels=CLASSES))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    axes[0].plot(tree_steps, f1_curve, "o-", color="#10b981", linewidth=2.4)
    axes[0].set_title("Validation Macro F1 vs Ensemble Trees", fontweight="bold")
    axes[0].set_xlabel("Number of Trees")
    axes[0].set_ylabel("Macro F1 (%)")
    axes[1].plot(tree_steps, ll_curve, "s-", color="#ef4444", linewidth=2.4)
    axes[1].set_title("Validation Multi-Class Log-Loss vs Trees", fontweight="bold")
    axes[1].set_xlabel("Number of Trees")
    axes[1].set_ylabel("Log-Loss")
    fig.suptitle("06 — RandomForest Convergence & Generalization Curves", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(cfg.REPORTS_DIR / "06_training_curves_f1_loss.png")
    plt.close(fig)

    # Chart 07: Multiclass ROC Curves & Probability Calibration
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)
    for sid in CLASSES:
        fpr, tpr, _ = roc_curve(y_te_bin[:, sid], probs[:, sid])
        roc_a = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, color=COLORS[sid], lw=2, label=f"{SHORT[sid]} (AUC={roc_a:.4f})")
    axes[0].plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title(f"One-vs-Rest ROC Curves (Macro AUC={macro_auc:.4f})", fontweight="bold")
    axes[0].legend(fontsize=8, loc="lower right")

    prob_true, prob_pred = calibration_curve(y_bin_true, y_bin_prob, n_bins=10)
    axes[1].plot(prob_pred, prob_true, "o-", color="#0284c7", lw=2.3, label=f"AquaPure RF (Brier={brier:.4f})")
    axes[1].plot([0, 1], [0, 1], "--", color="#94a3b8", label="Perfect Calibration")
    axes[1].set_xlabel("Mean Predicted Action Probability")
    axes[1].set_ylabel("Empirical Positive Fraction")
    axes[1].set_title("Binary Safety Reliability Curve", fontweight="bold")
    axes[1].legend(fontsize=8.5)
    fig.suptitle("07 — ROC-AUC Discrimination & Probability Calibration", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(cfg.REPORTS_DIR / "07_roc_and_probability_calibration.png")
    plt.close(fig)

    # Chart 08: Feature Importances & Sensor Correlation Matrix
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)
    imps = clf.feature_importances_
    order = np.argsort(imps)
    axes[0].barh([MODEL_FEATS[i] for i in order], imps[order] * 100.0, color="#0ea5e9")
    axes[0].set_xlabel("Importance (%)")
    axes[0].set_title("Feature Importance Ranking", fontweight="bold")
    corr = np.corrcoef(Xs, rowvar=False)
    im = axes[1].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    axes[1].set_xticks(range(len(MODEL_FEATS)))
    axes[1].set_yticks(range(len(MODEL_FEATS)))
    axes[1].set_xticklabels(MODEL_FEATS, rotation=38, ha="right", fontsize=7.5)
    axes[1].set_yticklabels(MODEL_FEATS, fontsize=7.5)
    axes[1].set_title("Sensor Feature Correlation Matrix", fontweight="bold")
    axes[1].grid(False)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    fig.suptitle("08 — Feature Attribution & Inter-Sensor Correlation", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(cfg.REPORTS_DIR / "08_feature_importance_and_correlation.png")
    plt.close(fig)

    # Chart 09: Edge Inference Speedup & State Confidence Distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=180)
    bars = axes[0].bar(["Scikit-Learn RF", "Compiled Fast-Forest"], [sk_latency_ms, fast_latency_ms],
                       color=["#94a3b8", "#10b981"], width=0.5)
    axes[0].set_ylabel("Latency per Sample (ms)")
    axes[0].set_title("Raspberry Pi 3 Edge Inference Latency", fontweight="bold")
    for b, val in zip(bars, [sk_latency_ms, fast_latency_ms]):
        axes[0].text(b.get_x() + b.get_width() / 2, val, f"{val:.4f} ms", ha="center", va="bottom", fontweight="bold")

    max_conf = np.max(probs, axis=1) * 100.0
    axes[1].hist(max_conf, bins=30, color="#8b5cf6", alpha=0.82, edgecolor="white")
    axes[1].axvline(90.0, color="#ef4444", linestyle="--", lw=1.8, label="High-Accuracy Gate (90%)")
    axes[1].set_xlabel("Predicted Top-1 Confidence (%)")
    axes[1].set_ylabel("Test Samples")
    axes[1].set_title("Prediction Confidence Distribution", fontweight="bold")
    axes[1].legend()
    fig.suptitle("09 — Edge Deployment Latency & High-Accuracy Confidence Profile", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(cfg.REPORTS_DIR / "09_edge_latency_and_confidence.png")
    plt.close(fig)

    print("[5/5] Saving model bundle & metrics summary...")
    rep_txt = classification_report(y_te, preds, target_names=CLASS_NAMES, digits=4)
    bin_rep_txt = classification_report(y_bin_true, y_bin_pred, target_names=["SAFE_PURE", "ACTION_NEEDED"], digits=4)
    full_txt = (
        "=== NEXTRONIC AQUAPURE AI — 6-STATE CLASSIFICATION REPORT ===\n\n"
        + rep_txt
        + "\n=== BINARY SAFETY GATE (SAFE_PURE vs ACTION_NEEDED) ===\n\n"
        + bin_rep_txt
        + "\n=== REAL HARDWARE HOLDOUT ===\n"
        + json.dumps(real_summary, indent=2) + "\n"
    )
    (cfg.REPORTS_DIR / "classification_report.txt").write_text(full_txt, encoding="utf-8")

    summary = {
        "model_type": "RandomForestClassifier (70 trees, max_depth=10) + Compiled Fast-Forest",
        "features": MODEL_FEATS,
        "train_rows": int(len(y_tr)),
        "test_rows": int(len(y_te)),
        "total_rows": int(len(y)),
        "fast_inference_ms": fast_latency_ms,
        "sklearn_inference_ms": sk_latency_ms,
        "metrics_multiclass": {
            "accuracy": round(acc, 5),
            "macro_f1": round(macro_f1, 5),
            "weighted_f1": round(weighted_f1, 5),
            "macro_precision": round(macro_prec, 5),
            "macro_recall": round(macro_rec, 5),
            "macro_roc_auc": round(macro_auc, 5),
            "log_loss": round(val_ll, 5),
        },
        "metrics_binary": {
            "accuracy": round(b_acc, 5),
            "precision": round(b_prec, 5),
            "recall": round(b_rec, 5),
            "f1": round(b_f1, 5),
            "macro_f1": round(b_macro_f1, 5),
            "brier_score": round(brier, 5),
        },
        "real_hardware_holdout": real_summary,
        "feature_importances": {f: round(float(v), 5) for f, v in zip(MODEL_FEATS, clf.feature_importances_)},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (cfg.REPORTS_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    joblib.dump({
        "model": clf,
        "fast_forest_py": str(ff_path),
        "features": MODEL_FEATS,
        "classes": CLASSES,
        "class_names": CLASS_NAMES,
        "short_names": SHORT,
        "summary": summary,
    }, cfg.MODEL_PATH, compress=3)

    print("\n================ AQUAPURE TRAINING COMPLETE ================")
    print(f"Runtime             : {summary['runtime_seconds']}s")
    print(f"6-Class Accuracy    : {acc * 100:.2f}% | Macro F1: {macro_f1:.4f} | ROC-AUC: {macro_auc:.4f}")
    print(f"Binary Safety Acc   : {b_acc * 100:.2f}% | Brier: {brier:.5f}")
    print(f"Fast-Forest Latency : {fast_latency_ms:.4f} ms / sample (sklearn: {sk_latency_ms:.3f} ms)")
    print(f"Model saved         : {cfg.MODEL_PATH}")
    print(f"Charts saved        : 9 PNG charts in {cfg.REPORTS_DIR}")
    print("============================================================\n")


if __name__ == "__main__":
    main()
