import os, json, re
import numpy as np
import cv2
from PIL import Image
from google import genai
from google.genai import types

# Model priority list (3.5 minimum)
GEMINI_MODELS = ["gemini-3.5-flash", "gemini-3.5-pro"]


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    return genai.Client(api_key=api_key) if api_key else None


def generate_with_fallback(client, contents, temperature=0.1):
    last_err = None
    for model_name in GEMINI_MODELS:
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(temperature=temperature)
            )
        except Exception as e:
            last_err = e
    raise last_err


def _parse_json_obj(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def _to_px(v):
    return float(np.clip(float(v) / 1000.0 * 256.0, 0, 255))


def gemini_locate_iceball_prior(gray_u8):
    """
    Uses Gemini Vision to locate the hypoattenuating iceball on a CBCT slice.
    The cryoprobe may or may not be visible, and the ice can have any shape.

    Returns (att, seed):
      att  : float32 (256, 256) spatial attention map in [0, 1]
             (blurred polygon mask if a contour was given, else Gaussian from the box)
      seed : uint8 (256, 256) filled-polygon mask (0/255) following the ice contour,
             or None if Gemini only gave a box
    Returns (None, None) if no iceball is visible or on any failure.
    """
    client = get_client()
    if client is None:
        return None, None
    try:
        pil_img = Image.fromarray(gray_u8).convert("RGB")
        prompt = (
            "Analyze this Cone-Beam CT (CBCT) cryoablation slice. Find the iceball: the hypoattenuating "
            "(darker than surrounding tissue) region created by freezing. Its shape is irregular and is NOT "
            "necessarily oval or round; it may be elongated, lobulated, or distorted by adjacent structures "
            "(air, bone, organ boundaries). The cryoprobe/needle may be visible or may be absent from this "
            "slice: do not rely on it and do not outline it unless it lies inside the ice. "
            "If no iceball is visible, return {\"box_2d\": null, \"polygon\": null}. "
            "Otherwise return ONLY a JSON object with: "
            "'box_2d' = [ymin, xmin, ymax, xmax] and "
            "'polygon' = a list of 8 to 30 [y, x] points tracing the outer contour of the iceball in order, "
            "all coordinates scaled 0 to 1000."
        )
        resp = generate_with_fallback(client, [pil_img, prompt], temperature=0.1)
        data = _parse_json_obj(resp.text)
        if not data:
            return None, None

        # Polygon (preferred): follows the real, possibly irregular, ice contour
        seed = None
        poly = data.get("polygon")
        if isinstance(poly, list) and len(poly) >= 3:
            try:
                pts = np.array([[_to_px(p[1]), _to_px(p[0])] for p in poly], dtype=np.float32)  # (x, y)
                m = np.zeros((256, 256), dtype=np.uint8)
                cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 255)
                if np.count_nonzero(m) >= 40:
                    seed = m
            except Exception:
                seed = None

        box = data.get("box_2d")
        have_box = isinstance(box, list) and len(box) == 4
        if seed is None and not have_box:
            return None, None  # nothing usable / no iceball visible

        if seed is not None:
            # Soft attention map: polygon blurred so the ROI is slightly larger than the contour
            att = cv2.GaussianBlur(seed.astype(np.float32) / 255.0, (0, 0), sigmaX=10, sigmaY=10)
            att = att / max(float(att.max()), 1e-6)
            ys, xs = np.where(seed > 0)
            shown = [int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())]
            print(f"[Gemini Vision] Iceball contour found: bbox(px 256)={shown}, area={int(np.count_nonzero(seed))}px")
        else:
            ymin, xmin, ymax, xmax = [_to_px(v) for v in box]
            cy, cx = (ymin + ymax) / 2.0, (xmin + xmax) / 2.0
            sy = max((ymax - ymin) / 2.0, 22.0)
            sx = max((xmax - xmin) / 2.0, 22.0)
            yy, xx = np.ogrid[:256, :256]
            att = np.exp(-(((xx - cx) ** 2) / (2 * sx ** 2) + ((yy - cy) ** 2) / (2 * sy ** 2)))
            print(f"[Gemini Vision] Iceball box only: box={[int(v) for v in box]} (no contour)")

        return att.astype(np.float32), seed
    except Exception as e:
        print(f"[Gemini Vision] ROI fallback to physics prior ({e})")
        return None, None


def gemini_review_dosimetry(overlay_path, dos_dict, out_txt_path):
    """
    Sends the final isotherm overlay image (0C red, -20C yellow, -40C cyan) and CCD dosimetry
    parameters to Gemini 3.5 to generate a structured margin & protocol decision report.
    """
    client = get_client()
    if client is None:
        return
    try:
        pil_img = Image.open(overlay_path)
        prompt = f"""You are a cryoablation dosimetry research assistant reviewing a CBCT slice with predicted isotherms:
- Red contour: Visible 0°C freezing front
- Yellow contour: Estimated -20°C lethal isotherm (effective LIR = {dos_dict['lir20']*100:.1f}%)
- Cyan contour: Estimated -40°C lethal isotherm (effective LIR = {dos_dict['lir40']*100:.1f}%)
- Protocol: System {dos_dict['sys']} ({dos_dict['cfg']}), {dos_dict['power_pct']}% power, {dos_dict['cycles']} cycles x {dos_dict['freeze_min']} min ({dos_dict['thaw']} thaw)
- Cumulative Cold Dose (CCD): {dos_dict['ccd_sec']:.0f} s | Predicted Marginal Kill: {dos_dict['kill_prob']*100:.1f}% ({dos_dict['tier']})

Provide a concise, structured technical note (under 180 words) covering:
1. Visual alignment of the predicted 0°C boundary with the hypoattenuating iceball (and probe track, if visible on this slice).
2. Proximity of the 0°C margin to adjacent high-risk anatomy visible on the slice.
3. Dosimetric assessment based on the LIR contraction and CCD kill probability (whether cycle escalation, power adjustment, or multi-probe overlap is warranted for -20°C vs -40°C targets).
Include a brief disclaimer that this is research decision-support only."""

        resp = generate_with_fallback(client, [pil_img, prompt], temperature=0.2)
        with open(out_txt_path, "w") as f:
            f.write(resp.text.strip() + "\n")
        print(f"[Gemini 3.5 Advisor] Saved clinical dosimetry note to {os.path.basename(out_txt_path)}")
    except Exception as e:
        print(f"[Gemini 3.5 Advisor] Skipped review ({e})")
