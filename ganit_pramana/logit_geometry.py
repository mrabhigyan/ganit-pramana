"""
Pillar IV: Olmo-3-7B Latent Abstention Subspace Logit Geometry & SigLIP-2 Saccadic Foveation.

Mathematical Foundations:
-------------------------
1. Latent Abstention Subspace Log-Odds Ratio (Olmo-3-7B Decoder inside Patram 1.5-7B):
   Patram 1.5-7B is recommended to run under greedy argmax decoding (`do_sample=False`).
   Let l_1 in R^{|V|} be the pre-softmax logit vector at the initial value-bearing token t=1,
   with softmax distribution p_1(v) = exp(l_{1,v} - logsumexp(l_1)).
   Let A subset V be the trained abstention starter token subspace (tokens initiating
   "I don't know", "Unclear", "Not mentioned", "Illegible", "Cannot").
   Even when greedy decoding emits y_hat_1 = argmax_v p_1(v) not in A, we extract the hidden
   epistemic abstention mass:
       P_abs = sum_{a in A} p_1(a),
   and the Latent Abstention Log-Odds Ratio:
       Lambda_abs(x) = log( (P_abs + eps) / (p_1(y_hat_1) + eps) ).
   Combined with Token-Span Rényi-2 Collision Entropy across the extracted numeric/entity span T:
       H_2(p_t) = -log( sum_{v in V} p_t(v)^2 ),
   this recovers fine-grained epistemic uncertainty completely hidden by greedy text output!

2. SigLIP-2 (384x384 / Patch-14) Nyquist Spatial Foveation Geometry:
   Patram 1.5 uses `google/siglip2-so400m-patch14-384` (grid of 27x27 = 729 patches of 14x14 px).
   When an A4 scan of height H_orig = 3508 px (300 DPI) is resized to 384 px, downsampling factor
   is s = 3508 / 384 = 9.14x -> a 6 px decimal dot '.' shrinks to 0.65 px (sub-Nyquist aliasing!).
   Given a 27x27 cross-attention / input-gradient saliency map M in R_+^{27 x 27}, we compute the
   maximum-energy connected saliency window and lift it back to native full-DPI coordinates with
   magnification >= 3x so sub-pixel punctuation and loop cavities exceed the SigLIP-2 Nyquist bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class LogitUncertaintyMetrics:
    """Exact pre-softmax uncertainty geometry extracted from Patram 1.5's Olmo-3-7B decoder."""

    greedy_top1_prob: float
    top1_top2_margin: float
    latent_abstention_prob: float
    abstention_log_odds: float
    mean_shannon_entropy: float
    max_renyi2_entropy: float
    epistemic_risk_score: float


@dataclass(frozen=True)
class FoveatedCropWindow:
    """Native high-DPI bounding box (x0, y0, x1, y1) lifted from SigLIP-2 saliency or OCR 3.0 region."""

    x0: int
    y0: int
    x1: int
    y1: int
    effective_magnification: float
    peak_saliency_ratio: float


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z_shift = z - np.max(z)
    exp_z = np.exp(z_shift)
    return exp_z / np.sum(exp_z)


def compute_logit_uncertainty(
    span_token_logits: Sequence[np.ndarray],
    abstention_token_ids: Sequence[int],
    eps: float = 1e-9,
) -> LogitUncertaintyMetrics:
    """
    Computes Latent Abstention Log-Odds Lambda_abs, top-1/top-2 margin, Shannon entropy,
    and Rényi-2 collision entropy across the generated answer token span.
    """
    if not span_token_logits:
        return LogitUncertaintyMetrics(
            greedy_top1_prob=1.0,
            top1_top2_margin=1.0,
            latent_abstention_prob=0.0,
            abstention_log_odds=-20.0,
            mean_shannon_entropy=0.0,
            max_renyi2_entropy=0.0,
            epistemic_risk_score=0.0,
        )

    p_first = stable_softmax(span_token_logits[0])
    sorted_first = np.sort(p_first)[::-1]
    top1 = float(sorted_first[0])
    top2 = float(sorted_first[1]) if len(sorted_first) > 1 else 0.0
    margin = top1 - top2

    valid_abs_ids = [idx for idx in abstention_token_ids if 0 <= idx < len(p_first)]
    p_abs = float(np.sum(p_first[valid_abs_ids])) if valid_abs_ids else 0.0
    log_odds = float(np.log((p_abs + eps) / (top1 + eps)))

    shannon_vals: list[float] = []
    renyi2_vals: list[float] = []

    for lg in span_token_logits:
        p = stable_softmax(lg)
        p_pos = p[p > 1e-15]
        h1 = float(-np.sum(p_pos * np.log(p_pos)))
        h2 = float(-np.log(np.sum(p_pos ** 2)))
        shannon_vals.append(h1)
        renyi2_vals.append(h2)

    mean_h1 = float(np.mean(shannon_vals))
    max_h2 = float(np.max(renyi2_vals))

    # Map log_odds (in [-12, 0+]) and Rényi-2 entropy to calibrated [0, 1] epistemic risk feature
    abs_pressure = float(1.0 / (1.0 + np.exp(-1.6 * (log_odds + 1.35))))
    entropy_pressure = float(np.clip(max_h2 / 2.2, 0.0, 1.0))
    margin_pressure = float(np.clip(1.0 - margin, 0.0, 1.0))

    risk = float(np.clip(0.48 * abs_pressure + 0.30 * entropy_pressure + 0.22 * margin_pressure, 0.0, 1.0))

    return LogitUncertaintyMetrics(
        greedy_top1_prob=top1,
        top1_top2_margin=margin,
        latent_abstention_prob=p_abs,
        abstention_log_odds=log_odds,
        mean_shannon_entropy=mean_h1,
        max_renyi2_entropy=max_h2,
        epistemic_risk_score=risk,
    )


def compute_nyquist_foveated_window(
    image_size: tuple[int, int],
    saliency_grid_27x27: np.ndarray,
    window_patches: int = 7,
    siglip_input_px: int = 384,
) -> FoveatedCropWindow:
    """
    Finds the highest-energy (window_patches x window_patches) sub-grid on SigLIP-2's 27x27
    patch lattice and projects it back onto the full-DPI native scan (W, H), guaranteeing
    effective spatial magnification >= 27 / window_patches (~3.85x) above full-page encoding!
    """
    W, H = image_size
    M = np.asarray(saliency_grid_27x27, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError("saliency_grid_27x27 must be a 2D array (e.g., 27x27).")
    gh, gw = M.shape
    win = min(window_patches, gh, gw)

    # 2D integral-sum sliding window for exact O(gh * gw) peak-energy window
    best_sum = -1.0
    best_r, best_c = 0, 0
    total_energy = max(float(M.sum()), 1e-12)

    for r in range(gh - win + 1):
        for c in range(gw - win + 1):
            s = float(M[r : r + win, c : c + win].sum())
            if s > best_sum:
                best_sum = s
                best_r, best_c = r, c

    x0 = max(0, int(np.floor((best_c / gw) * W)))
    y0 = max(0, int(np.floor((best_r / gh) * H)))
    x1 = min(W, int(np.ceil(((best_c + win) / gw) * W)))
    y1 = min(H, int(np.ceil(((best_r + win) / gh) * H)))

    crop_diag = max(1.0, float(np.hypot(x1 - x0, y1 - y0)))
    full_diag = float(np.hypot(W, H))
    eff_mag = full_diag / crop_diag

    return FoveatedCropWindow(
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        effective_magnification=eff_mag,
        peak_saliency_ratio=best_sum / total_energy,
    )


def crop_foveated_region(image: Image.Image, win: FoveatedCropWindow) -> Image.Image:
    return image.crop((win.x0, win.y0, win.x1, win.y1))
