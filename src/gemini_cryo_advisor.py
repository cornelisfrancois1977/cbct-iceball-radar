import os, json, re
import numpy as np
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

def gemini_locate_iceball_prior(gray_u8):
    """
    Uses Gemini 3.5 Vision to locate the cryoprobe / ablation zone bounding box [ymin, xmin, ymax, xmax]
    (normalized 0-1000) and converts it into a 256x256 Gaussian spatial attention map.
    """
    client = get_client()
    if client is None:
        return None
    try:
        pil_img = Image.fromarray(gray_u8).convert("RGB")
        prompt = (
            "Analyze this Cone-Beam CT (CBCT) cryoablation slice. Locate the cryoablation probe tip/track "
            "(hyperdense bright metal shaft or dark air track) and the surrounding hypoattenuating iceball zone. "
            "Return ONLY a JSON object with key 'box_2d' containing [ymin, xmin, ymax, xmax] scaled 0 to 1000."
        )
        resp = generate_with_fallback(client, [pil_img, prompt], temperature=0.1)
        match = re.search(r"\{.*\}", resp.text, re.DOTALL)
        if not match:
            return None
        box = json.loads(match.group(0)).get("box_2d")
        if not box or len(box) != 4:
            return None

        ymin, xmin, ymax, xmax = [np.clip(v / 1000.0 * 256.0, 0, 255) for v in box]
        cy, cx = (ymin + ymax) / 2.0, (xmin + xmax) / 2.0
        sy = max((ymax - ymin) / 2.0, 22.0)
        sx = max((xmax - xmin) / 2.0, 22.0)

        yy, xx = np.ogrid[:256, :256]
        att = np.exp(-(((xx - cx) ** 2) / (2 * sx ** 2) + ((yy - cy) ** 2) / (2 * sy ** 2)))
        print(f"[Gemini 3.5 Vision] Located ablation ROI at box={[int(v) for v in box]}")
        return att.astype(np.float32)
    except Exception as e:
        print(f"[Gemini 3.5 Vision] ROI fallback to physics prior ({e})")
        return None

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
1. Visual alignment of the predicted 0°C boundary with the hypoattenuating iceball and probe track.
2. Proximity of the 0°C margin to adjacent high-risk anatomy visible on the slice.
3. Dosimetric assessment based on the LIR contraction and CCD kill probability (whether cycle escalation, power adjustment, or multi-probe overlap is warranted for -20°C vs -40°C targets).
Include a brief disclaimer that this is research decision-support only."""

        resp = generate_with_fallback(client, [pil_img, prompt], temperature=0.2)
        with open(out_txt_path, "w") as f:
            f.write(resp.text.strip() + "\n")
        print(f"[Gemini 3.5 Advisor] Saved clinical dosimetry note to {os.path.basename(out_txt_path)}")
    except Exception as e:
        print(f"[Gemini 3.5 Advisor] Skipped review ({e})")
