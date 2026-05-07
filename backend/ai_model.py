from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

BASE_DIR     = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_PATH   = ARTIFACT_DIR / "isoforest.joblib"
SCALER_PATH  = ARTIFACT_DIR / "scaler.joblib"
META_PATH    = ARTIFACT_DIR / "meta.json"

FEATURE_ORDER = [
    "volume", "area", "bbox_x", "bbox_y", "bbox_z",
    "face_count", "edge_count", "vertex_count",
    "compactness", "surface_to_volume",
    "aspect_ratio_xy", "aspect_ratio_xz", "aspect_ratio_yz",
]


# ─────────────────────────────────────────────────────────────────────────────
# 1.  TRAINING DATA
#     Represents healthy, closed, manufacturable solids across all size ranges.
# ─────────────────────────────────────────────────────────────────────────────

def _make_training_data(n: int = 5000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)

    # Sizes from 1 mm (small fastener) to 500 mm (large structural part)
    bx = rng.uniform(1.0, 500.0, n)
    by = rng.uniform(1.0, 500.0, n)
    bz = rng.uniform(1.0, 300.0, n)

    # Healthy solids: compactness always meaningful (0.10 – 0.95)
    compactness = rng.uniform(0.10, 0.95, n)
    volume      = bx * by * bz * compactness

    # Surface area close to the theoretical box surface (× noise factor)
    area = 2.0 * (bx * by + bx * bz + by * bz) * rng.uniform(0.75, 1.25, n)

    face_count   = rng.integers(6,   120, n)
    edge_count   = rng.integers(12,  360, n)
    vertex_count = rng.integers(8,   200, n)

    sv  = area / (volume + 1e-9)
    rxy = bx   / (by   + 1e-9)
    rxz = bx   / (bz   + 1e-9)
    ryz = by   / (bz   + 1e-9)

    return np.column_stack([
        volume, area, bx, by, bz,
        face_count, edge_count, vertex_count,
        compactness, sv, rxy, rxz, ryz,
    ]).astype(np.float64)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  TRAIN + SAVE
# ─────────────────────────────────────────────────────────────────────────────

def train_and_save_artifacts() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    X      = _make_training_data()
    scaler = StandardScaler()
    Xs     = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators  = 400,
        contamination = 0.03,   # only 3% of healthy data treated as outlier
        max_samples   = "auto",
        random_state  = 0,
        n_jobs        = -1,
    )
    model.fit(Xs)
    scores = model.decision_function(Xs)

    # Use 5th–95th percentile so one extreme sample doesn't compress all others
    p5  = float(np.percentile(scores, 5))
    p95 = float(np.percentile(scores, 95))

    joblib.dump(model,  MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    META_PATH.write_text(json.dumps({
        "feature_order": FEATURE_ORDER,
        "p5":  p5,
        "p95": p95,
    }, indent=2), encoding="utf-8")
    print(f"[ai_model] trained — p5={p5:.4f}  p95={p95:.4f}")


def load_artifacts():
    if not (MODEL_PATH.exists() and SCALER_PATH.exists() and META_PATH.exists()):
        train_and_save_artifacts()
    return (
        joblib.load(MODEL_PATH),
        joblib.load(SCALER_PATH),
        json.loads(META_PATH.read_text(encoding="utf-8")),
    )


# ─────────────────────────────────────────────────────────────────────────────
# 3.  FEATURE VECTOR
# ─────────────────────────────────────────────────────────────────────────────

def _to_vec(payload: Dict) -> np.ndarray:
    vol  = float(payload.get("volume", 0.0))
    area = float(payload.get("area",   0.0))
    bx   = max(float(payload.get("bbox_x", 1e-9)), 1e-9)
    by   = max(float(payload.get("bbox_y", 1e-9)), 1e-9)
    bz   = max(float(payload.get("bbox_z", 1e-9)), 1e-9)
    fc   = int(payload.get("face_count",   0))
    ec   = int(payload.get("edge_count",   0))
    vc   = int(payload.get("vertex_count", 0))

    comp = float(payload.get("compactness") or (vol / (bx * by * bz + 1e-9)))
    sv   = float(payload.get("surface_to_volume") or (area / (vol + 1e-9) if vol > 0 else 9999.0))
    rxy  = float(payload.get("aspect_ratio_xy")   or (bx / (by + 1e-9)))
    rxz  = float(payload.get("aspect_ratio_xz")   or (bx / (bz + 1e-9)))
    ryz  = float(payload.get("aspect_ratio_yz")   or (by / (bz + 1e-9)))

    return np.array([[vol, area, bx, by, bz, fc, ec, vc,
                      comp, sv, rxy, rxz, ryz]], dtype=np.float64)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  RULE-BASED SCORER  (PRIMARY — 70 % of final score)
#
#     Scores 0–100 purely from geometry rules.
#     0  = perfect healthy solid (basic cube, normal part)
#     100 = completely invalid / dangerous geometry
# ─────────────────────────────────────────────────────────────────────────────

def _rule_score(payload: Dict) -> Tuple[int, str, list]:
    """
    Returns (rule_score 0-100, forced_risk_level or '', list_of_reasons).
    """
    score        = 0
    forced_level = ""
    reasons      = []

    vol  = float(payload.get("volume", 0.0))
    area = float(payload.get("area",   0.0))
    bx   = max(float(payload.get("bbox_x", 1e-9)), 1e-9)
    by   = max(float(payload.get("bbox_y", 1e-9)), 1e-9)
    bz   = max(float(payload.get("bbox_z", 1e-9)), 1e-9)
    fc   = int(payload.get("face_count",   0))
    ec   = int(payload.get("edge_count",   0))
    vc   = int(payload.get("vertex_count", 0))

    bbox_vol  = bx * by * bz
    comp      = float(payload.get("compactness") or (vol / (bbox_vol + 1e-9)))
    sv        = float(payload.get("surface_to_volume") or (area / (vol + 1e-9) if vol > 0 else 9999.0))
    max_ar    = max(bx / (by + 1e-9), bx / (bz + 1e-9), by / (bz + 1e-9))
    min_dim   = min(bx, by, bz)

    # ── CRITICAL FAILURES (score 70–100, force HIGH) ──────────────────────────

    # Open or unclosed mesh: has surface but no volume
    if area > 0 and vol < 0.1:
        score        += 75
        forced_level  = "HIGH"
        reasons.append(f"Open/unclosed solid — area={area:.2f} but volume={vol:.4f}")

    # Completely empty geometry
    elif vol <= 0 and area <= 0:
        score        += 80
        forced_level  = "HIGH"
        reasons.append("Empty geometry — no volume and no surface area")

    # No vertices with no volume (invalid solid)
    if vc == 0 and vol <= 0:
        score        += 20
        forced_level  = "HIGH"
        reasons.append("Zero vertices and zero volume — solid is invalid")

    # ── SEVERE (score 35–55) ──────────────────────────────────────────────────

    # Critically thin wall (< 0.5 mm)
    if min_dim < 0.5 and vol > 0:
        score        += 50
        forced_level  = "HIGH"
        reasons.append(f"Critically thin: min dimension = {min_dim:.3f} mm")
    elif min_dim < 2.0 and vol > 0:
        score        += 20
        reasons.append(f"Thin dimension: {min_dim:.3f} mm")

    # Extreme aspect ratio
    if max_ar > 25:
        score        += 45
        forced_level  = forced_level or "HIGH"
        reasons.append(f"Extreme aspect ratio {max_ar:.1f} — likely to fail under load")
    elif max_ar > 10:
        score        += 22
        reasons.append(f"High aspect ratio {max_ar:.1f} — slender geometry")
    elif max_ar > 5:
        score        += 8
        reasons.append(f"Moderate aspect ratio {max_ar:.1f}")

    # Surface-to-volume ratio (open mesh indicator)
    if sv > 500:
        score        += 40
        forced_level  = forced_level or "HIGH"
        reasons.append(f"Extremely high S/V ratio {sv:.1f} — likely open mesh")
    elif sv > 100:
        score        += 20
        reasons.append(f"High S/V ratio {sv:.1f}")
    elif sv > 50:
        score        += 8
        reasons.append(f"Elevated S/V ratio {sv:.1f}")

    # ── MEDIUM (score 10–25) ──────────────────────────────────────────────────

    # Very low compactness (hollow / fragmented)
    if 0 < comp < 0.01:
        score += 30
        reasons.append(f"Near-zero compactness {comp:.5f} — extremely sparse geometry")
    elif 0 < comp < 0.04:
        score += 15
        reasons.append(f"Low compactness {comp:.4f} — hollow or fragmented")
    elif 0 < comp < 0.10:
        score += 5
        reasons.append(f"Below-average compactness {comp:.3f}")

    # Geometric complexity
    if fc > 200 or ec > 600:
        score += 12
        reasons.append(f"Very complex: {fc} faces, {ec} edges")
    elif fc > 80 or ec > 250:
        score += 5
        reasons.append(f"Complex geometry: {fc} faces, {ec} edges")

    # Vertex/face count mismatch (sign of broken topology)
    if fc > 0 and vc > 0:
        ratio = vc / (fc + 1e-9)
        if ratio < 0.4 or ratio > 5.0:
            score += 10
            reasons.append(f"Unusual vertex/face ratio {ratio:.2f} — possible topology error")

    # If nothing triggered at all → healthy geometry
    if not reasons:
        reasons.append("No geometry issues detected")

    return int(min(score, 100)), forced_level, reasons


# ─────────────────────────────────────────────────────────────────────────────
# 5.  ISOLATION FOREST SCORER  (SECONDARY — 30 % of final score)
# ─────────────────────────────────────────────────────────────────────────────

def _iso_score(payload: Dict) -> int:
    """Returns 0-100 anomaly score from IsolationForest."""
    model, scaler, meta = load_artifacts()
    vec = _to_vec(payload)
    xs  = scaler.transform(vec)

    raw = float(model.decision_function(xs)[0])
    p5  = float(meta["p5"])
    p95 = float(meta["p95"])

    # Normalise: high raw score = normal → low risk
    norm  = (raw - p5) / (p95 - p5 + 1e-9)
    score = int(np.clip((1.0 - norm) * 100.0, 0, 100))
    return score


# ─────────────────────────────────────────────────────────────────────────────
# 6.  FINAL PREDICT  (public API used by main.py)
# ─────────────────────────────────────────────────────────────────────────────

def predict_risk(payload: Dict) -> Dict:
    rule_score, forced_level, reasons = _rule_score(payload)
    iso_score                         = _iso_score(payload)

    # For clean geometry (rule_score=0), iso noise must not push score up
    # So iso only contributes when rule_score is already elevated
    if rule_score == 0:
        final_score = int(np.clip(iso_score * 0.15, 0, 15))  # max 15 for clean geometry
    else:
        final_score = int(np.clip(rule_score * 0.75 + iso_score * 0.25, 0, 100))

    # Risk level
    if forced_level:
        risk_level = forced_level
    elif final_score <= 15:
        risk_level = "LOW"
    elif final_score <= 50:
        risk_level = "MEDIUM"
    else:
        risk_level = "HIGH"

    return {
        "risk_score":   final_score,
        "rule_score":   rule_score,
        "iso_score":    iso_score,
        "risk_level":   risk_level,
        "is_anomaly":   risk_level == "HIGH",
        "rule_reasons": reasons,
        "feature_order": FEATURE_ORDER,
    }