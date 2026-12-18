#!/usr/bin/env python3
"""
gemini_cryo_advisor_multi_llm.py — Free-tier multi-provider advisor for Iceball CBCT `pipeline_2d.py`.
Uses ONLY your 3 free API providers (no credit card):
  - Google AI Studio Gemini (`GEMINI_API_KEY`)
  - Groq Console (`GROQ_API_KEY`, vision via `qwen/qwen3.6-27b`, text via `openai/gpt-oss-120b`)
  - OpenRouter (`OPENROUTER_API_KEY`, zero-cost `openrouter/free` router)

Never fabricates measurements — if no API key is configured or all providers fail, returns `(None, None)`
for localization and writes a deterministic summary for dosimetry review.
"""
from __future__ import annotations

import json
import os
from typing import Any

import cv2
import numpy as np

try:
    import llm_router as _router
except ImportError:
    from . import llm_router as _router  # type: ignore


def _encode_png(arr_u8: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", arr_u8)
    if not ok:
        raise ValueError("Failed to encode image as PNG")
    return buf.tobytes()


def gemini_locate_iceball_prior(gray_u8: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    Locate a candidate hypodense cryoablation iceball ROI prior on a 256x256 CBCT slice.
    Matches the exact return contract expected by `pipeline_2d.py`:
        returns (attention_map_float32_0_1_or_None, seed_mask_uint8_0_255_or_None)
    """
    h, w = gray_u8.shape[:2]
    try:
        png_bytes = _encode_png(gray_u8)
    except Exception:
        return None, None

    prompt = (
        "You are assisting a research CBCT cryoablation segmentation pipeline. "
        "Identify the most plausible hypodense (darker) iceball region in this 256x256 grayscale slice. "
        'Reply strictly with JSON: {"found": true/false, "bbox": [x1, y1, x2, y2], "polygon": [[x, y], ...]} '
        "using normalized 0-1000 coordinates."
    )
    data, used = _router.generate_json(
        prompt,
        temperature=0.1,
        image_bytes=png_bytes,
        image_mime="image/png",
        timeout=30,
    )
    if not isinstance(data, dict) or not data.get("found"):
        return None, None

    try:
        att = np.zeros((h, w), dtype=np.float32)
        seed = np.zeros((h, w), dtype=np.uint8)

        bbox = data.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            x1, y1, x2, y2 = [int(np.clip(float(v) / 1000.0 * s, 0, s - 1)) for v, s in zip(bbox, (w, h, w, h))]
            if x2 > x1 and y2 > y1:
                att[y1:y2 + 1, x1:x2 + 1] = 0.6

        poly = data.get("polygon")
        if isinstance(poly, list) and len(poly) >= 3:
            pts = np.array(
                [[int(np.clip(float(p[0]) / 1000.0 * w, 0, w - 1)), int(np.clip(float(p[1]) / 1000.0 * h, 0, h - 1))] for p in poly],
                dtype=np.int32,
            )
            cv2.fillPoly(seed, [pts], 255)
            cv2.fillPoly(att, [pts], 1.0)
        elif np.any(att > 0):
            seed = None
        else:
            return None, None

        print(f"[CRYO_ADVISOR] Prior localized via {used}")
        return att, seed
    except Exception as e:
        print(f"[CRYO_ADVISOR] Failed to parse prior from {used}: {e}")
        return None, None


def gemini_review_dosimetry(image_path: str, dosimetry: dict[str, Any], out_txt_path: str) -> str:
    """
    Generate a concise research dosimetry review and save it to `out_txt_path`.
    Rotates vision across Gemini -> Groq (Qwen 3.6 27B) -> OpenRouter free; falls back to text-only if needed.
    """
    summary_json = json.dumps(dosimetry, indent=2, default=str)
    prompt = (
        "Provide a concise research-only cryoablation CBCT dosimetry review (4-6 sentences) based ONLY on these "
        "computed parameters and the attached overlay image if available. Flag the validation tier explicitly "
        "and do not invent patient data or clinical outcomes.\n\n"
        f"Dosimetry JSON:\n{summary_json}"
    )

    img_bytes = None
    if image_path and os.path.exists(image_path):
        with open(image_path, "rb") as f:
            img_bytes = f.read()

    txt, used = _router.generate_text(prompt, temperature=0.1, image_bytes=img_bytes, image_mime="image/png", timeout=35, return_meta=True)
    if not txt:
        txt, used = _router.generate_text(prompt, temperature=0.1, image_bytes=None, timeout=35, return_meta=True)

    os.makedirs(os.path.dirname(out_txt_path) or ".", exist_ok=True)
    header = f"LLM Provider: {used or 'deterministic-fallback'}\n"
    body = txt or (
        f"System {dosimetry.get('sys')} ({dosimetry.get('cfg')}), power {dosimetry.get('power_pct')}%, "
        f"{dosimetry.get('cycles')} cycle(s) x {dosimetry.get('freeze_min')} min ({dosimetry.get('thaw')} thaw). "
        f"CCD={int(dosimetry.get('ccd_sec', 0))} s, modeled kill probability={dosimetry.get('kill_prob', 0)*100:.1f}%, "
        f"tier={dosimetry.get('tier')}. (No external LLM key available; deterministic summary written.)"
    )
    report = f"{header}\n{body}\n"
    with open(out_txt_path, "w", encoding="utf-8") as f:
        f.write(report)
    return report
