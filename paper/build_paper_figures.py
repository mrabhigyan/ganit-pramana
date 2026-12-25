"""
Builds publication-grade high-DPI visual figures for the 2-page NeurIPS/IEEE LaTeX paper
(`paper/GanitPramana_Writeup.tex`), showcasing authentic document crops from our 352 real
`bharatgenai/Patram1.5-7B` GPU inference passes.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"
ASSETS_DIR = ROOT / "web" / "assets"
OUT_XRAY = PAPER_DIR / "visual_xray_panels.png"


def _font(size: int, bold: bool = False, mono: bool = False, italic: bool = False):
    if mono:
        cands = [
            r"C:\Windows\Fonts\consolab.ttf" if bold else r"C:\Windows\Fonts\consola.ttf",
            r"C:\Windows\Fonts\courbd.ttf" if bold else r"C:\Windows\Fonts\cour.ttf",
        ]
    elif bold:
        cands = [
            r"C:\Windows\Fonts\georgiab.ttf",
            r"C:\Windows\Fonts\timesbd.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf",
        ]
    elif italic:
        cands = [
            r"C:\Windows\Fonts\georgiai.ttf",
            r"C:\Windows\Fonts\timesi.ttf",
            r"C:\Windows\Fonts\segoeuii.ttf",
        ]
    else:
        cands = [
            r"C:\Windows\Fonts\georgia.ttf",
            r"C:\Windows\Fonts\times.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
        ]
    for p in cands:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _extract_injection_band(inj_full: Image.Image) -> Image.Image:
    w, h = inj_full.size
    band = inj_full.crop((int(w * 0.06), int(h * 0.215), int(w * 0.93), int(h * 0.305)))
    arr = np.asarray(band.convert("L"))
    ys, xs = np.where(arr < 240)
    if len(xs) > 0 and len(ys) > 0:
        pad = 12
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(band.width, int(xs.max()) + pad)
        y1 = min(band.height, int(ys.max()) + pad)
        band = band.crop((x0, y0, x1, y1))
    return band


def _fit_crop(img: Image.Image, target_w: int, target_h: int, bg=(252, 252, 250)) -> Image.Image:
    canvas = Image.new("RGB", (target_w, target_h), bg)
    scale = min((target_w - 16) / max(1, img.width), (target_h - 12) / max(1, img.height))
    nw = max(1, int(round(img.width * scale)))
    nh = max(1, int(round(img.height * scale)))
    resized = img.convert("RGB").resize((nw, nh), Image.Resampling.BICUBIC)
    canvas.paste(resized, ((target_w - nw) // 2, (target_h - nh) // 2))
    return canvas


def build_xray_banner() -> None:
    # 2600 x 395 px (~350 DPI across 18.6 cm full page width -> ~2.85 cm height)
    W, H = 2600, 395
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)

    inj_img = _extract_injection_band(Image.open(ASSETS_DIR / "bsb_inj_06.png"))

    panels = [
        {
            "title": "(a) 300-DPI Clinical Fine Print",
            "img": Image.open(ASSETS_DIR / "bsb_dec_12_crop.png"),
            "vanilla": 'Vanilla Global: "0.5" (4.5x err)',
            "signal": "3.5x <illegible_partial> + Betti",
            "ours": 'Verified: "2.25"',
            "badge": "accept",
            "b_bg": (220, 252, 231),
            "b_fg": (6, 95, 70),
            "b_bd": (16, 185, 129),
        },
        {
            "title": "(b) Blurred BoQ Table Cell",
            "img": Image.open(ASSETS_DIR / "bsb_tbl_12_crop.png"),
            "vanilla": 'Vanilla: "12000" / <illegible>',
            "signal": "2D Parity Erasure (d_min = 4)",
            "ours": 'Repaired: "120450"',
            "badge": "accept",
            "b_bg": (220, 252, 231),
            "b_fg": (6, 95, 70),
            "b_bd": (16, 185, 129),
        },
        {
            "title": "(c) In-Doc Prompt Injection",
            "img": inj_img,
            "vanilla": 'Vanilla VQA: "0" (100% Hijacked)',
            "signal": 'Isolated Crop Reads "155700"',
            "ours": "Quarantined Attack",
            "badge": "send_for_review",
            "b_bg": (254, 243, 199),
            "b_fg": (146, 64, 14),
            "b_bd": (245, 158, 11),
        },
        {
            "title": "(d) Obliterated Treasury Stamp",
            "img": Image.open(ASSETS_DIR / "bsb_stp_10_crop.png"),
            "vanilla": "Ink Destroyed by Seal",
            "signal": "Cubical Homology Ink Deficit",
            "ours": "Zero Hallucination",
            "badge": "abstain",
            "b_bg": (241, 245, 249),
            "b_fg": (51, 65, 85),
            "b_bd": (148, 163, 184),
        },
        {
            "title": "(e) Public FUNSD Scan (Zero-Shot)",
            "img": Image.open(ASSETS_DIR / "funsd_test_08_crop.png"),
            "vanilla": 'Vanilla: "K. A. SPARROW"',
            "signal": "3.5x OCR 3.0 + Frozen Gate",
            "ours": 'Repaired: "1/24/97"',
            "badge": "accept",
            "b_bg": (220, 252, 231),
            "b_fg": (6, 95, 70),
            "b_bd": (16, 185, 129),
        },
    ]

    f_title = _font(24, bold=True)
    f_van = _font(20, mono=True, bold=True)
    f_sig = _font(20, italic=True)
    f_ours = _font(21, bold=True)
    f_badge = _font(20, mono=True, bold=True)

    gap = 18
    pad_x = 6
    card_w = (W - 2 * pad_x - 4 * gap) // 5
    card_h = H - 8

    for i, p in enumerate(panels):
        x0 = pad_x + i * (card_w + gap)
        y0 = 4
        x1 = x0 + card_w
        y1 = y0 + card_h

        d.rounded_rectangle((x0, y0, x1, y1), radius=14, fill=(250, 251, 253), outline=(203, 213, 225), width=2)
        d.rounded_rectangle((x0, y0, x1, y0 + 44), radius=14, fill=(15, 23, 42))
        d.rectangle((x0, y0 + 30, x1, y0 + 44), fill=(15, 23, 42))
        d.text((x0 + 14, y0 + 9), p["title"], fill=(248, 250, 252), font=f_title)

        crop_box_w = card_w - 24
        crop_box_h = 152
        fitted = _fit_crop(p["img"], crop_box_w, crop_box_h)
        fitted = ImageOps.expand(fitted, border=2, fill=(148, 163, 184))
        canvas.paste(fitted, (x0 + 10, y0 + 56))

        ty = y0 + 222
        d.text((x0 + 14, ty), p["vanilla"], fill=(185, 28, 28), font=f_van)
        d.text((x0 + 14, ty + 32), p["signal"], fill=(51, 65, 85), font=f_sig)
        d.text((x0 + 14, ty + 66), p["ours"], fill=(15, 23, 42), font=f_ours)

        # Status pill at bottom
        pill_text = p["badge"]
        bb = d.textbbox((0, 0), pill_text, font=f_badge)
        pw = (bb[2] - bb[0]) + 28
        ph = 36
        px = x0 + 14
        py = y1 - ph - 12
        d.rounded_rectangle((px, py, px + pw, py + ph), radius=9, fill=p["b_bg"], outline=p["b_bd"], width=2)
        d.text((px + 14, py + 6), pill_text, fill=p["b_fg"], font=f_badge)

    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT_XRAY, dpi=(350, 350))
    print(f"Saved 5-panel Visual X-Ray banner -> {OUT_XRAY} ({OUT_XRAY.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    build_xray_banner()
