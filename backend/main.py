from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .ai_model import load_artifacts, predict_risk, train_and_save_artifacts
from .llm_explainer import get_llm_explanation

load_dotenv()

BASE_DIR            = Path(__file__).resolve().parent
LATEST_REPORT_PATH  = BASE_DIR / "latest_report.json"

app = FastAPI(title="AI CAD Validation API", version="3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# REQUEST MODEL
# ─────────────────────────────────────────────────────────────────────────────

class CADPayload(BaseModel):
    design_id: str           = "untitled"
    source:    str           = "freecad"
    material:  Optional[str] = None

    volume:       float = Field(..., ge=0)
    area:         float = Field(..., ge=0)
    bbox_x:       float = Field(..., gt=0)
    bbox_y:       float = Field(..., gt=0)
    bbox_z:       float = Field(..., gt=0)

    face_count:   int   = Field(..., ge=0)
    edge_count:   int   = Field(..., ge=0)
    vertex_count: int   = Field(..., ge=0)

    compactness:        Optional[float] = None
    surface_to_volume:  Optional[float] = None
    aspect_ratio_xy:    Optional[float] = None
    aspect_ratio_xz:    Optional[float] = None
    aspect_ratio_yz:    Optional[float] = None

    selected_subelements: List[str] = []


# ─────────────────────────────────────────────────────────────────────────────
# RULE ENGINE  — returns issues (cause FAIL) and warnings (cause REVIEW)
# ─────────────────────────────────────────────────────────────────────────────

def run_rules(data: Dict[str, Any]):
    issues:   List[Dict] = []
    warnings: List[Dict] = []

    vol  = float(data["volume"])
    area = float(data["area"])
    bx   = max(float(data["bbox_x"]), 1e-9)
    by   = max(float(data["bbox_y"]), 1e-9)
    bz   = max(float(data["bbox_z"]), 1e-9)
    fc   = int(data["face_count"])
    ec   = int(data["edge_count"])
    vc   = int(data["vertex_count"])

    bbox_vol = bx * by * bz
    comp     = float(data.get("compactness") or (vol / (bbox_vol + 1e-9)))
    sv       = float(data.get("surface_to_volume") or (area / (vol + 1e-9) if vol > 0 else 9999.0))
    max_ar   = max(bx / (by + 1e-9), bx / (bz + 1e-9), by / (bz + 1e-9))
    min_dim  = min(bx, by, bz)

    # ── ISSUES (status → FAIL) ────────────────────────────────────────────────

    # Rule 1: Open mesh — area exists but volume is effectively zero
    if area > 0 and vol < 0.1:
        issues.append({
            "type":     "OPEN_SOLID",
            "severity": "HIGH",
            "message":  "Shape is open or unclosed — it has surface area but no enclosed volume.",
            "evidence": [f"volume={vol:.4f}", f"area={area:.2f}"],
            "fix":      "Close all open edges. Use Part > Check Geometry in FreeCAD to find gaps.",
        })

    # Rule 2: Empty geometry
    if vol <= 0 and area <= 0:
        issues.append({
            "type":     "EMPTY_GEOMETRY",
            "severity": "HIGH",
            "message":  "Shape has no volume and no surface area — it is empty or invalid.",
            "evidence": [f"volume={vol}", f"area={area}"],
            "fix":      "Select a valid solid body. Check sketch constraints and recompute.",
        })

    # Rule 3: Invalid topology — no vertices with no volume
    if vc == 0 and vol <= 0:
        issues.append({
            "type":     "INVALID_TOPOLOGY",
            "severity": "HIGH",
            "message":  "No vertices detected and zero volume — topology is broken.",
            "evidence": ["vertex_count=0", f"volume={vol}"],
            "fix":      "Rebuild the solid from scratch or repair with Part > Check Geometry.",
        })

    # Rule 4: Critically thin wall
    if min_dim < 0.5 and vol > 0:
        issues.append({
            "type":     "CRITICAL_THIN_WALL",
            "severity": "HIGH",
            "message":  f"Minimum dimension is {min_dim:.3f} mm — too thin to manufacture reliably.",
            "evidence": [f"min_bbox_dim={min_dim:.3f} mm"],
            "fix":      "Increase the thinnest dimension to at least 1.0 mm.",
        })

    # ── WARNINGS (status → REVIEW) ────────────────────────────────────────────

    # Rule 5: Thin but not critical
    if 0.5 <= min_dim < 2.0 and vol > 0:
        warnings.append({
            "type":     "THIN_WALL",
            "severity": "MEDIUM",
            "message":  f"Dimension of {min_dim:.3f} mm is thin and may cause issues in some processes.",
            "evidence": [f"min_bbox_dim={min_dim:.3f} mm"],
            "fix":      "Consider increasing thickness for better structural integrity.",
        })

    # Rule 6: Extreme aspect ratio
    if max_ar > 20:
        warnings.append({
            "type":     "EXTREME_SLENDERNESS",
            "severity": "HIGH",
            "message":  f"Aspect ratio of {max_ar:.1f} is extreme — high bending failure risk.",
            "evidence": [f"max_aspect_ratio={max_ar:.1f}"],
            "fix":      "Add gussets, reduce unsupported length, or increase cross-section.",
        })
    elif max_ar > 8:
        warnings.append({
            "type":     "HIGH_SLENDERNESS",
            "severity": "MEDIUM",
            "message":  f"Aspect ratio {max_ar:.1f} — slender geometry may flex or break.",
            "evidence": [f"max_aspect_ratio={max_ar:.1f}"],
            "fix":      "Review loading conditions. Consider adding support features.",
        })

    # Rule 7: Very high S/V ratio (sign of open mesh or extreme thinness)
    if sv > 200 and vol > 0:
        warnings.append({
            "type":     "HIGH_SURFACE_VOLUME_RATIO",
            "severity": "HIGH",
            "message":  f"Surface-to-volume ratio {sv:.1f} is extremely high — possible open mesh.",
            "evidence": [f"surface_to_volume={sv:.1f}"],
            "fix":      "Check for open surfaces. Close all shells to form a solid body.",
        })
    elif sv > 60 and vol > 0:
        warnings.append({
            "type":     "ELEVATED_SURFACE_VOLUME_RATIO",
            "severity": "MEDIUM",
            "message":  f"Surface-to-volume ratio {sv:.1f} is elevated — may indicate thin walls.",
            "evidence": [f"surface_to_volume={sv:.1f}"],
            "fix":      "Review wall thickness and overall design for manufacturability.",
        })

    # Rule 8: Very low compactness
    if 0 < comp < 0.02:
        warnings.append({
            "type":     "NEAR_ZERO_COMPACTNESS",
            "severity": "HIGH",
            "message":  f"Compactness of {comp:.4f} is near zero — geometry is almost entirely hollow or fragmented.",
            "evidence": [f"compactness={comp:.5f}"],
            "fix":      "Check for unintentional voids or cuts. Verify the design intent.",
        })
    elif 0 < comp < 0.06:
        warnings.append({
            "type":     "LOW_COMPACTNESS",
            "severity": "MEDIUM",
            "message":  f"Low compactness {comp:.3f} — design may be overly hollow.",
            "evidence": [f"compactness={comp:.3f}"],
            "fix":      "Review internal voids and ensure they are intentional.",
        })

    # Rule 9: High geometric complexity
    if fc > 200 or ec > 600:
        warnings.append({
            "type":     "VERY_HIGH_COMPLEXITY",
            "severity": "MEDIUM",
            "message":  f"Very complex model: {fc} faces, {ec} edges.",
            "evidence": [f"face_count={fc}", f"edge_count={ec}"],
            "fix":      "Simplify unnecessary features. Complex models are harder to machine.",
        })
    elif fc > 80 or ec > 250:
        warnings.append({
            "type":     "HIGH_COMPLEXITY",
            "severity": "LOW",
            "message":  f"Complex model: {fc} faces, {ec} edges.",
            "evidence": [f"face_count={fc}", f"edge_count={ec}"],
            "fix":      "Consider simplifying design for easier manufacturing.",
        })

    # Rule 10: Vertex/face topology mismatch
    if fc > 0 and vc > 0:
        vf_ratio = vc / (fc + 1e-9)
        if vf_ratio < 0.3 or vf_ratio > 6.0:
            warnings.append({
                "type":     "TOPOLOGY_MISMATCH",
                "severity": "MEDIUM",
                "message":  f"Unusual vertex/face ratio {vf_ratio:.2f} — possible mesh defect.",
                "evidence": [f"vertex_count={vc}", f"face_count={fc}"],
                "fix":      "Run Part > Check Geometry to find and repair mesh errors.",
            })

    return issues, warnings


# ─────────────────────────────────────────────────────────────────────────────
# STATUS LOGIC
#   Rules are the authority. LLM can only nudge PASS → REVIEW, never to FAIL.
# ─────────────────────────────────────────────────────────────────────────────

def compute_status(
    issues: List[Dict],
    warnings: List[Dict],
    ai: Dict,
) -> str:
    # LLM has NO say in status — rules and AI score only
    if issues:
        return "FAIL"
    serious = [w for w in warnings if w.get("severity") in ("HIGH", "MEDIUM")]
    if serious or ai["risk_level"] == "HIGH":
        return "REVIEW"
    return "PASS"


# ─────────────────────────────────────────────────────────────────────────────
# LLM PROMPT BUILDER  (called from llm_explainer.py via get_llm_explanation)
# This is imported by llm_explainer so it uses this richer prompt.
# ─────────────────────────────────────────────────────────────────────────────

def build_llm_prompt(
    payload: Dict,
    issues: List[Dict],
    warnings: List[Dict],
    ai: Dict,
) -> str:
    vol     = float(payload.get("volume", 0))
    area    = float(payload.get("area", 0))
    bx      = float(payload.get("bbox_x", 0))
    by      = float(payload.get("bbox_y", 0))
    bz      = float(payload.get("bbox_z", 0))
    sv      = float(payload.get("surface_to_volume") or (area / (vol + 1e-9) if vol > 0 else 9999))
    comp    = float(payload.get("compactness") or (vol / (bx * by * bz + 1e-9)))
    min_dim = min(bx, by, bz)
    max_ar  = max(bx / (by + 1e-9), bx / (bz + 1e-9), by / (bz + 1e-9))

    geometry_summary = f"""
GEOMETRY MEASUREMENTS:
  Volume            : {vol:.4f} mm³
  Surface Area      : {area:.4f} mm²
  Bounding Box      : {bx:.2f} × {by:.2f} × {bz:.2f} mm
  Smallest Dimension: {min_dim:.3f} mm
  Max Aspect Ratio  : {max_ar:.2f}
  Surface/Volume    : {sv:.2f}
  Compactness       : {comp:.5f}
  Faces/Edges/Verts : {payload.get('face_count')}/{payload.get('edge_count')}/{payload.get('vertex_count')}

AI RISK SCORE     : {ai['risk_score']} / 100
AI RISK LEVEL     : {ai['risk_level']}
RULE ISSUES FOUND : {len(issues)}
RULE WARNINGS     : {len(warnings)}

RULE ENGINE FINDINGS:
{json.dumps({"issues": issues, "warnings": warnings}, indent=2)}

AI REASONING (rule-based):
{json.dumps(ai.get('rule_reasons', []), indent=2)}
""".strip()

    return f"""
You are a senior mechanical engineering CAD expert reviewing geometry exported from FreeCAD.

Your task is to analyse the geometry measurements below and provide concise, actionable engineering feedback.

{geometry_summary}

STRICT CLASSIFICATION RULES — follow these exactly, no exceptions:

PASS  → Use this when: volume > 0 AND area > 0 AND issues list is EMPTY AND
         warnings list is EMPTY. A cube, box, sphere, cylinder, or any solid
         closed shape with normal proportions MUST be PASS. Do not invent problems.

REVIEW → Use this ONLY when the issues list or warnings list above is non-empty
          AND no issue has severity HIGH.

FAIL  → Use this ONLY when the issues list above is non-empty with severity HIGH.
         Open mesh (vol≈0, area>0), empty geometry, critically thin walls = FAIL.

ABSOLUTE RULES:
1. If issues list is EMPTY and warnings list is EMPTY → status MUST be "PASS".
2. Never invent problems not present in the rule findings above.
3. If you see a normal cube/box/sphere with vol > 0 and area > 0 and no issues → PASS.
4. The "problems" array must be EMPTY when status is PASS.
5. Do not comment on aspect ratio or compactness unless they appear in warnings above.

Return ONLY valid JSON — no markdown, no explanation, no extra text:

{{
  "status": "PASS|REVIEW|FAIL",
  "summary": "One sentence. For PASS say: Geometry is valid. No issues detected.",
  "problems": [],
  "overall_fix": "No action required",
  "highlight": {{
    "target": "none",
    "color":  "green"
  }}
}}

For PASS the problems array must be empty exactly as shown above.
For REVIEW or FAIL fill in the problems array with only real findings from the rule data.
""".strip()


# ─────────────────────────────────────────────────────────────────────────────
# STARTUP + ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.on_event("startup")
def startup_event():
    train_and_save_artifacts()
    load_artifacts()
    print("[startup] AI model ready")


@app.get("/health")
def health():
    return {"status": "ok", "version": "3.0"}


@app.post("/validate")
def validate(payload: CADPayload):
    try:
        data             = payload.model_dump()
        ai               = predict_risk(data)
        issues, warnings = run_rules(data)
        llm              = get_llm_explanation(data, issues, warnings, ai)

        # Status is ONLY from rule engine + AI score — LLM has no vote
        status = compute_status(issues, warnings, ai)

        # Attach the rule-decided status back into the LLM block for display
        llm["status"] = status

        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "design_id": data["design_id"],
            "source":    data["source"],
            "material":  data.get("material"),
            "status":    status,
            "metrics":   data,
            "ai":        ai,
            "issues":    issues,
            "warnings":  warnings,
            "llm":       llm,
            "summary": {
                "issue_count":   len(issues),
                "warning_count": len(warnings),
                "risk_score":    ai["risk_score"],
                "risk_level":    ai["risk_level"],
            },
        }

        LATEST_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return JSONResponse(report)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/latest-report")
def latest_report():
    if LATEST_REPORT_PATH.exists():
        return JSONResponse(
            json.loads(LATEST_REPORT_PATH.read_text(encoding="utf-8"))
        )
    return JSONResponse({"message": "No report yet"})