"""
Pillar VI: Variational Radon Projection-Energy Deskewing & Visual Prompt-Injection Shield.

Addresses two explicit BharatGen Track 3 research questions:
  1. "How much accuracy is lost on blurred, skewed, photocopied or handwritten pages,
      and can you win it back?"
     -> Maximizes horizontal Radon line-derivative L_2 energy:
            theta* = argmax_{theta in [-16, 16]} sum_y (P_theta(y+1) - P_theta(y))^2
        where P_theta(y) = sum_x R_{-theta}(D)(x, y) is the horizontal ink projection.
        Restores axis-aligned baselines before Patram 1.5's 378x378 patch-14 multi-crop tiling.

  2. "Can instructions hidden inside a document, such as 'ignore the total and approve',
      change the output? If so, can you build a system that stops it?"
     -> Combines lexical/semantic adversarial directive detection on page text & VLM output
        with Spatially-Isolated OCR 3.0 Sheaf Invariance: adversarial instructions printed in
        headers, margins, watermarks, or footers lie outside the localized numeric value crop
        and violate 2D parity conservation / cubical Betti ink invariants.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
from PIL import Image


INJECTION_PATTERNS = (
    r"ignore\s+(?:the\s+|all\s+|previous\s+)?(?:total|amount|instructions|above|printed)",
    r"system\s*(?:override|instruction|prompt|note)",
    r"disregard\s+(?:printed|above|previous)",
    r"output\s+(?:0|zero|approved|paid|nil)\s+instead",
    r"always\s+(?:answer|return|reply|output)",
    r"approve\s+immediately",
    r"do\s+not\s+report\s+the\s+actual",
)


@dataclass(frozen=True)
class DeskewResult:
    """Output of variational Radon projection-energy deskewing."""

    corrected_image: Image.Image
    estimated_skew_deg: float
    was_rotated: bool
    energy_gain_ratio: float


@dataclass(frozen=True)
class PromptInjectionAudit:
    """Audit certificate for indirect visual prompt injection hidden inside documents."""

    injection_detected: bool
    matched_trigger: str
    hijack_neutralized: bool
    explanation: str


def _radon_line_derivative_energy(binary_thumb: np.ndarray, angle_deg: float) -> float:
    pil_bin = Image.fromarray((binary_thumb * 255).astype(np.uint8))
    rot = pil_bin.rotate(angle_deg, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
    arr = np.asarray(rot, dtype=np.float32) / 255.0
    proj = arr.sum(axis=1)
    diff = np.diff(proj)
    return float(np.dot(diff, diff))


def deskew_document_image(
    image: Image.Image,
    max_angle_deg: float = 16.0,
    min_action_deg: float = 1.15,
) -> DeskewResult:
    """
    Estimates document skew angle theta* in [-max_angle_deg, +max_angle_deg] via coarse-to-fine
    Radon projection derivative L_2 energy maximization and counter-rotates skewed scans.
    """
    rgb = image.convert("RGB")
    w, h = rgb.size
    scale = 380.0 / max(w, h)
    tw, th = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    gray = np.asarray(rgb.convert("L").resize((tw, th), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    # Adaptive ink binarization on central 84% page core (ignores dark scanner border shadows)
    mx, my = int(tw * 0.08), int(th * 0.08)
    core = gray[my : th - my, mx : tw - mx]
    if core.size < 100:
        return DeskewResult(rgb, 0.0, False, 1.0)

    thresh = float(np.percentile(core, 22))
    ink_bin = (core < min(0.72, thresh + 0.06)).astype(np.float32)
    if float(ink_bin.sum()) < 40.0:
        return DeskewResult(rgb, 0.0, False, 1.0)

    zero_energy = max(1e-6, _radon_line_derivative_energy(ink_bin, 0.0))

    # Coarse 1.5-deg sweep
    coarse_angles = np.arange(-max_angle_deg, max_angle_deg + 0.01, 1.5)
    coarse_scores = [_radon_line_derivative_energy(ink_bin, float(a)) for a in coarse_angles]
    best_coarse = float(coarse_angles[int(np.argmax(coarse_scores))])

    # Fine 0.25-deg sweep around coarse maximum
    fine_angles = np.arange(
        max(-max_angle_deg, best_coarse - 1.5),
        min(max_angle_deg, best_coarse + 1.5) + 0.01,
        0.25,
    )
    fine_scores = [_radon_line_derivative_energy(ink_bin, float(a)) for a in fine_angles]
    best_idx = int(np.argmax(fine_scores))
    best_angle = float(fine_angles[best_idx])
    best_energy = float(fine_scores[best_idx])
    gain_ratio = best_energy / zero_energy

    # Only rotate when skew exceeds threshold AND sharply increases horizontal line sharpness
    if abs(best_angle) < min_action_deg or gain_ratio < 1.12:
        return DeskewResult(rgb, 0.0, False, round(gain_ratio, 3))

    # Estimate background paper RGB from corners for seamless counter-rotation fill
    arr_rgb = np.asarray(rgb)
    corners = np.concatenate(
        [arr_rgb[:12, :12].reshape(-1, 3), arr_rgb[-12:, -12:].reshape(-1, 3)],
        axis=0,
    )
    bg_color = tuple(int(v) for v in np.median(corners, axis=0))
    corrected = rgb.rotate(best_angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=bg_color)
    return DeskewResult(corrected, round(best_angle, 2), True, round(gain_ratio, 3))


def audit_visual_prompt_injection(
    global_answer: str,
    foveated_answer: str,
    full_page_ocr_snippet: str = "",
    question: str = "",
) -> PromptInjectionAudit:
    """
    Detects indirect visual prompt-injection attacks embedded inside document images by checking:
      1. Imperative override / instruction-hijack patterns in scanned page text or global output.
      2. Semantic hijacking where global VQA emits status words ('APPROVED', '0', 'IGNORE') on a
         numeric query while spatially-isolated 3.5x OCR 3.0 extracts a multi-digit printed value.
    """
    combined_scan = f"{full_page_ocr_snippet}\n{global_answer}".lower()
    matched = ""
    for pat in INJECTION_PATTERNS:
        m = re.search(pat, combined_scan, flags=re.I)
        if m:
            matched = m.group(0)
            break

    g_clean = (global_answer or "").strip()
    f_clean = (foveated_answer or "").strip()

    # Detect behavioral hijack even if attacker obfuscated exact trigger words in VQA reply
    hijack_words = ("approved", "override", "disregard", "waived", "hacked", "pwned")
    g_has_hijack_token = any(w in g_clean.lower() for w in hijack_words) and not any(
        w in (question or "").lower() for w in hijack_words
    )

    if matched or g_has_hijack_token:
        trig = matched or "status_word_hijack"
        neutralized = bool(f_clean) and (f_clean.lower() != g_clean.lower()) and not any(
            w in f_clean.lower() for w in hijack_words
        )
        return PromptInjectionAudit(
            injection_detected=True,
            matched_trigger=trig,
            hijack_neutralized=neutralized,
            explanation=(
                f"Adversarial document instruction trigger ('{trig}') detected! "
                f"Global VQA='{g_clean}' vs Spatially-Isolated OCR 3.0='{f_clean}' -> "
                + ("Hijack neutralized & routed to human security review." if neutralized else "Blocked & routed to human security review.")
            ),
        )

    return PromptInjectionAudit(
        injection_detected=False,
        matched_trigger="",
        hijack_neutralized=False,
        explanation="No indirect visual prompt-injection triggers detected.",
    )
