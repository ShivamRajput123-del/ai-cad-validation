from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL_NAME = os.getenv("GROQ_MODEL", "llama3-70b-8192").strip()


def _client() -> OpenAI:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing in .env")
    return OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT BUILDER
# LLM job: write explanations ONLY.
# Status is decided by the rule engine — LLM must never override it.
# ─────────────────────────────────────────────────────────────────────────────

def build_prompt(
    payload: Dict[str, Any],
    issues:  List[Dict[str, Any]],
    warnings: List[Dict[str, Any]],
    ai: Dict[str, Any],
) -> str:

    # Pull only the meaningful geometry values — don't dump everything
    vol     = float(payload.get("volume",  0))
    area    = float(payload.get("area",    0))
    bx      = float(payload.get("bbox_x",  0))
    by      = float(payload.get("bbox_y",  0))
    bz      = float(payload.get("bbox_z",  0))
    fc      = int(payload.get("face_count",   0))
    ec      = int(payload.get("edge_count",   0))
    vc      = int(payload.get("vertex_count", 0))
    comp    = float(payload.get("compactness", 0) or 0)
    sv      = float(payload.get("surface_to_volume", 0) or 0)
    min_dim = min(bx, by, bz) if all([bx, by, bz]) else 0
    max_ar  = max(
        bx / (by + 1e-9),
        bx / (bz + 1e-9),
        by / (bz + 1e-9),
    ) if all([bx, by, bz]) else 0

    has_issues   = len(issues) > 0
    has_warnings = len(warnings) > 0
    risk_score   = int(ai.get("risk_score", 0))
    risk_level   = str(ai.get("risk_level", "LOW"))

    # Determine what the rule engine already decided so LLM matches it
    if has_issues:
        rule_status = "FAIL"
        highlight_color = "red"
    elif has_warnings:
        rule_status = "REVIEW"
        highlight_color = "yellow"
    else:
        rule_status = "PASS"
        highlight_color = "green"

    return f"""
You are a senior mechanical engineering CAD expert reviewing a FreeCAD geometry export.

GEOMETRY SUMMARY:
  Volume             : {vol:.4f} mm³
  Surface Area       : {area:.4f} mm²
  Bounding Box       : {bx:.2f} × {by:.2f} × {bz:.2f} mm
  Smallest Dimension : {min_dim:.3f} mm
  Max Aspect Ratio   : {max_ar:.2f}
  Surface/Volume     : {sv:.2f}
  Compactness        : {comp:.5f}
  Faces/Edges/Verts  : {fc} / {ec} / {vc}

AI RISK SCORE : {risk_score} / 100
AI RISK LEVEL : {risk_level}

RULE ENGINE FINDINGS (these are facts — do not contradict them):
  Issues (FAIL-level problems)  : {json.dumps(issues,   indent=2)}
  Warnings (REVIEW-level)       : {json.dumps(warnings, indent=2)}

THE STATUS HAS ALREADY BEEN DECIDED BY THE RULE ENGINE: {rule_status}
You MUST return status = "{rule_status}" exactly. Do not change it.

YOUR JOB:
- Write a clear one-sentence summary explaining WHY the status is {rule_status}.
- List ONLY problems that appear in the rule findings above. Do NOT invent new problems.
- If issues and warnings are both empty → status is PASS, problems array must be EMPTY,
  summary must say "Geometry is valid. No issues detected."
- If issues exist → describe them clearly and give a concrete FreeCAD fix.
- If only warnings exist → describe the risk and how to address it.

STRICT RULES:
1. status MUST be exactly "{rule_status}" — never change it.
2. A normal cube, box, or sphere with vol > 0 and area > 0 and no rule findings = PASS.
3. problems array MUST be empty when status is PASS.
4. Never mention aspect ratio, compactness, or surface/volume unless they appear in warnings above.
5. Return JSON only — no markdown, no extra text.

Return this exact JSON structure:

{{
  "status": "{rule_status}",
  "summary": "one sentence explanation",
  "problems": [
    {{
      "type": "OPEN_SOLID|THIN_WALL|SLENDER_GEOMETRY|HIGH_COMPLEXITY|EMPTY_GEOMETRY|TOPOLOGY_ERROR|MANUFACTURABILITY|NONE",
      "severity": "LOW|MEDIUM|HIGH",
      "why_it_matters": "engineering reason",
      "evidence": ["measurement that triggered this"],
      "fix": "exact step to fix this in FreeCAD"
    }}
  ],
  "overall_fix": "single most important action, or No action required if PASS",
  "highlight": {{
    "target": "whole_object|selected_face|selected_edge|none",
    "color":  "{highlight_color}"
  }}
}}
""".strip()


# ─────────────────────────────────────────────────────────────────────────────
# JSON EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────

def _extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    text = re.sub(r"```json|```", "", text).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            pass
    # Return None-status fallback — status will be set by rule engine in main.py
    return {
        "status":      None,
        "summary":     "Could not parse LLM response — rule engine result applies.",
        "problems":    [],
        "overall_fix": "Check server logs for LLM output.",
        "highlight":   {"target": "none", "color": "green"},
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def get_llm_explanation(
    payload:  Dict[str, Any],
    issues:   List[Dict[str, Any]],
    warnings: List[Dict[str, Any]],
    ai:       Dict[str, Any],
) -> Dict[str, Any]:

    prompt = build_prompt(payload, issues, warnings, ai)
    client = _client()

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role":    "system",
                    "content": (
                        "You are a CAD validation assistant. "
                        "Return ONLY valid JSON. No markdown. "
                        "No explanation. No text before or after the JSON object."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=1024,
            response_format={"type": "json_object"},
        )

        if not response.choices:
            return _safe_fallback("LLM returned empty response")

        content = (response.choices[0].message.content or "").strip()
        if not content:
            return _safe_fallback("LLM returned no content")

        result = _extract_json(content)

        # Safety net: strip status from LLM result so main.py always wins
        result.pop("status", None)
        return result

    except Exception as e:
        print(f"[llm_explainer] ERROR: {e}")
        return _safe_fallback(f"LLM call failed: {e}")


def _safe_fallback(reason: str) -> Dict[str, Any]:
    """
    Returns a neutral fallback — no status field so the rule engine in
    main.py is the sole authority on PASS / REVIEW / FAIL.
    """
    return {
        "status":      None,
        "summary":     reason,
        "problems":    [],
        "overall_fix": "Re-run validation.",
        "highlight":   {"target": "none", "color": "green"},
    }