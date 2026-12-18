#!/usr/bin/env python3
"""
gemini_cryo_advisor_multi_llm.py — Drop-in multi-provider advisor for Iceball CBCT `pipeline_2d.py`.
Rename to `gemini_cryo_advisor.py` alongside `pipeline_2d.py` (or import directly).

Rotation policy:
  - Vision prior localization (`gemini_locate_iceball_prior`): Gemini 3.8 Flash -> Mistral 5 Nano/Flash
  - Dosimetry review (`gemini_review_dosimetry`): Gemini 3.8 Flash -> Mistral 5 Nano/Flash -> DeepSeek Flash (text-only fallback)

Zero extra SDK dependencies: uses `llm_router.py` if present, otherwise built-in `requests` REST calls.
Never fabricates measurements — if no API key is configured or all providers fail, returns `(None, None)`
for localization and writes a structured deterministic summary for dosimetry review.
"""
from __future__ import annotations

import base64
import json
import os
import time
from typing import Any

import cv2
import numpy as np
import requests

try:
    import llm_router as _router
except ImportError:
    _router = None

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_FALLBACK_MODEL = os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")

MISTRAL_URL = "https://api.mistral.ai/v1/chat/completions"
MISTRAL_MODEL = os.environ.get("MISTRAL_MODEL", "mistral-5-nano")
MISTRAL_FALLBACK_MODEL = os.environ.get("MISTRAL_FALLBACK_MODEL", "mistral-5-flash")

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
DEEPSEEK_FALLBACK_MODEL = os.environ.get("DEEPSEEK_FALLBACK_MODEL", "deepseek-v4-pro")

LLM_PROVIDER_ORDER = [
    p.strip().lower()
    for p in os.environ.get("LLM_PROVIDER_ORDER", "gemini,mistral,deepseek").split(",")
    if p.strip()
]


def _encode_png(arr_u8: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", arr_u8)
    if not ok:
        raise ValueError("Failed to encode image as PNG")
    return buf.tobytes()


def _fallback_call(
    prompt: str,
    *,
    json_mode: bool = False,
    image_bytes: bytes | None = None,
    image_mime: str = "image/png",
    timeout: int = 35,
) -> tuple[str | None, str | None]:
    if _router is not None:
        return _router.generate_text(
            prompt,
            json_mode=json_mode,
            image_bytes=image_bytes,
            image_mime=image_mime,
            timeout=timeout,
            return_meta=True,
        )

    b64 = base64.b64encode(image_bytes).decode("ascii") if image_bytes else None
    for prov in LLM_PROVIDER_ORDER:
        if prov == "gemini":
            key = (os.environ.get("GEMINI_API_KEY") or "").strip()
            if not key:
                continue
            parts: list[dict[str, Any]] = [{"text": prompt}]
            if b64:
                parts.append({"inlineData": {"mimeType": image_mime, "data": b64}})
            cfg: dict[str, Any] = {"temperature": 0.1}
            if json_mode:
                cfg["responseMimeType"] = "application/json"
            for m in dict.fromkeys([GEMINI_MODEL, GEMINI_FALLBACK_MODEL]):
                try:
                    r = requests.post(
                        f"{GEMINI_BASE}/{m}:generateContent",
                        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                        json={"contents": [{"parts": parts}], "generationConfig": cfg},
                        timeout=timeout,
                    )
                    if r.status_code in (429, 500, 502, 503):
                        time.sleep(1.5)
                        continue
                    r.raise_for_status()
                    txt = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                    if txt:
                        return txt, f"gemini/{m}"
                except Exception:
                    continue
        elif prov == "mistral":
            key = (os.environ.get("MISTRAL_API_KEY") or "").strip()
            if not key:
                continue
            content: Any = (
                [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{b64}"}}]
                if b64 else prompt
            )
            payload: dict[str, Any] = {
                "messages": [
                    {"role": "system", "content": "Reply strictly with valid JSON." if json_mode else "Be concise and clinically rigorous."},
                    {"role": "user", "content": content},
                ],
                "temperature": 0.1,
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            for m in dict.fromkeys([MISTRAL_MODEL, MISTRAL_FALLBACK_MODEL]):
                try:
                    r = requests.post(
                        MISTRAL_URL,
                        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                        json={**payload, "model": m},
                        timeout=timeout,
                    )
                    if r.status_code in (429, 500, 502, 503):
                        time.sleep(1.5)
                        continue
                    r.raise_for_status()
                    txt = (r.json()["choices"][0]["message"]["content"] or "").strip()
                    if txt:
                        return txt, f"mistral/{m}"
                except Exception:
                    continue
        elif prov == "deepseek" and not b64:
            key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
            if not key:
                continue
            payload = {
                "messages": [
                    {"role": "system", "content": "Be concise and clinically rigorous."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.1,
            }
            for m in dict.fromkeys([DEEPSEEK_MODEL, DEEPSEEK_FALLBACK_MODEL]):
                pm = {**payload, "model": m}
                if m == "deepseek-flash":
                    pm["reasoning_effort"] = "none"
                try:
                    r = requests.post(
                        DEEPSEEK_URL,
                        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                        json=pm,
                        timeout=timeout,
                    )
                    if r.status_code in (429, 500, 502, 503):
                        time.sleep(1.5)
                        continue
                    r.raise_for_status()
                    txt = (r.json()["choices"][0]["message"]["content"] or "").strip()
                    if txt:
                        return txt, f"deepseek/{m}"
                except Exception:
                    continue
    return None, None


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
    raw, used = _fallback_call(prompt, json_mode=True, image_bytes=png_bytes, image_mime="image/png", timeout=30)
    if not raw:
        return None, None

    try:
        data = json.loads(raw)
        if not data.get("found"):
            return None, None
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
    Uses vision rotation (Gemini -> Mistral 5); falls back to text-only DeepSeek if vision APIs fail.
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

    # Try vision first (Gemini -> Mistral 5)
    txt, used = _fallback_call(prompt, json_mode=False, image_bytes=img_bytes, image_mime="image/png", timeout=35)
    # If vision failed and we have text-only providers (e.g., DeepSeek), retry text-only
    if not txt:
        txt, used = _fallback_call(prompt, json_mode=False, image_bytes=None, timeout=35)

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
