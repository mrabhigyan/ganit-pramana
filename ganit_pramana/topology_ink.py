"""
Pillar I & II: Planar Cubical Persistent Homology & Kantorovich-Rubinstein Ink Optimal Transport.

Mathematical Foundations:
-------------------------
1. Dual-Connectivity Planar Cubical Homology (Discrete Jordan Curve Theorem on Z^2):
   Let B_tau = {(u, v) in Omega : D(u, v) >= tau} be the excursion set of normalized ink
   darkness D : Omega -> [0, 1] at filtration threshold tau in (0, 1), embedded in a 1-pixel
   zero-padded frame Omega_pad.
   - 0th Betti number beta_0(B_tau): exact cardinality of 8-connected (Moore neighborhood)
     foreground components (filtered by minimum persistent area delta_area to suppress
     sub-pixel scanner shot noise).
   - 1st Betti number beta_1(B_tau): by planar Alexander Duality, exact cardinality of
     bounded 4-connected (von Neumann neighborhood) background cavities disjoint from the
     exterior boundary component partial(Omega_pad).
   - Pairing 8-adjacency on foreground with 4-adjacency on background guarantees exact
     topological consistency without diagonal-crossing paradoxes, yielding the planar
     Euler-Poincare invariant:
         chi(B_tau) = beta_0(B_tau) - beta_1(B_tau).

   Canonical Glyph Topological Signatures:
     '8', 'B', '%'           -> beta_1 = 2
     '0', '4', '6', '9', 'A' -> beta_1 = 1
     '1', '2', '3', '5', '7' -> beta_1 = 0
     Decimal '.' or '-'      -> increases beta_0 by +1 ('3.3' has beta_0 = 3 vs '33' beta_0 = 2).

2. 1D Kantorovich-Rubinstein Optimal Transport (Wasserstein-1 Distance):
   Projecting normalized ink density onto horizontal and vertical axes yields probability
   measures mu_x, nu_x on [0, 1]. By the Kantorovich-Rubinstein duality theorem on R,
   the exact 1-Wasserstein distance equals the L_1 distance between cumulative distribution
   functions:
       W_1(mu, nu) = integral_0^1 |F_mu(t) - F_nu(t)| dt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage


@dataclass(frozen=True)
class TopologicalSignature:
    """Topological & optimal-transport invariants of a binarized/filtered ink patch."""

    beta_0: int
    beta_1: int
    euler_characteristic: int
    euler_curve: tuple[int, ...]
    beta_0_curve: tuple[int, ...]
    beta_1_curve: tuple[int, ...]
    ink_mass_ratio: float


@dataclass(frozen=True)
class InkVerificationResult:
    """Closed-loop comparison between observed document ink and rendered VLM prediction."""

    predicted_text: str
    observed_sig: TopologicalSignature
    rendered_sig: TopologicalSignature
    delta_beta_0: int
    delta_beta_1: int
    euler_l1_distance: float
    wasserstein_x: float
    wasserstein_y: float
    composite_anomaly_score: float
    explanation: str


def to_ink_darkness(image: Image.Image | np.ndarray, autocontrast: bool = True) -> np.ndarray:
    """
    Converts an RGB/grayscale document crop into normalized ink darkness D in [0, 1],
    where 0.0 = pure background paper and 1.0 = darkest ink stroke.
    """
    if isinstance(image, np.ndarray):
        if image.ndim == 3:
            gray = np.mean(image[..., :3], axis=-1).astype(np.float32)
        else:
            gray = image.astype(np.float32)
        if gray.max() > 1.05:
            gray = gray / 255.0
        darkness = 1.0 - np.clip(gray, 0.0, 1.0)
    else:
        pil_gray = image.convert("L")
        if autocontrast:
            pil_gray = ImageOps.autocontrast(pil_gray, cutoff=1)
        arr = np.asarray(pil_gray, dtype=np.float32) / 255.0
        darkness = 1.0 - arr

    # Estimate local paper background via 90th-percentile brightness (10th-percentile darkness)
    bg_floor = float(np.percentile(darkness, 12))
    peak = float(np.percentile(darkness, 99))
    span = max(peak - bg_floor, 1e-4)
    normed = np.clip((darkness - bg_floor) / span, 0.0, 1.0)
    return normed.astype(np.float32)


def crop_to_ink_bbox(darkness: np.ndarray, threshold: float = 0.28, pad: int = 4) -> np.ndarray:
    """Tightly crops a normalized darkness field around active ink pixels for scale-invariant comparison."""
    mask = darkness >= threshold
    if not np.any(mask):
        return darkness
    ys, xs = np.where(mask)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(darkness.shape[0], int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(darkness.shape[1], int(xs.max()) + 1 + pad)
    return darkness[y0:y1, x0:x1]


def compute_betti_numbers_2d(
    binary_ink: np.ndarray,
    min_component_pixels: int = 4,
    min_hole_pixels: int = 4,
) -> tuple[int, int]:
    """
    Exact planar Betti numbers (beta_0, beta_1) using dual (8, 4)-connectivity:
      - Foreground ink uses 8-connectivity (3x3 full Moore structuring element).
      - Background cavities use 4-connectivity (von Neumann cross structuring element).
    """
    mask = binary_ink.astype(bool)
    # Pad by 1 pixel of background (False) so exterior paper forms a single connected component
    padded = np.pad(mask, pad_width=1, mode="constant", constant_values=False)

    # 1. Foreground 8-connected components -> beta_0
    struct_8 = np.ones((3, 3), dtype=int)
    fg_labels, num_fg = ndimage.label(padded, structure=struct_8)
    if num_fg == 0:
        return 0, 0

    fg_sizes = np.bincount(fg_labels.ravel())[1:]  # exclude label 0
    # Filter tiny 1-2 px scanner dust specks while keeping genuine punctuation dots (>= min_component_pixels)
    clean_padded = np.zeros_like(padded)
    valid_fg_ids = np.where(fg_sizes >= min_component_pixels)[0] + 1
    beta_0 = int(len(valid_fg_ids))
    if beta_0 == 0:
        return 0, 0
    clean_padded = np.isin(fg_labels, valid_fg_ids)

    # 2. Background 4-connected components on cleaned complex -> exterior + enclosed holes (beta_1)
    bg = ~clean_padded
    struct_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
    bg_labels, num_bg = ndimage.label(bg, structure=struct_4)
    if num_bg <= 1:
        return beta_0, 0

    exterior_label = int(bg_labels[0, 0])
    bg_sizes = np.bincount(bg_labels.ravel())
    beta_1 = 0
    for lbl in range(1, num_bg + 1):
        if lbl == exterior_label:
            continue
        if bg_sizes[lbl] >= min_hole_pixels:
            beta_1 += 1

    return beta_0, beta_1


def extract_topological_signature(
    darkness: np.ndarray,
    filtration_thresholds: Sequence[float] = (0.25, 0.35, 0.45, 0.55, 0.65),
    canonical_threshold: float = 0.42,
) -> TopologicalSignature:
    """
    Computes multi-threshold persistent Betti curves (beta_0(tau), beta_1(tau))
    and the Euler Characteristic Curve chi(tau) = beta_0(tau) - beta_1(tau).
    """
    cropped = crop_to_ink_bbox(darkness, threshold=0.25, pad=4)
    total_px = max(1, cropped.size)
    # Adaptive noise floor scaled to patch resolution so punctuation dots survive while 1px noise dies
    min_comp = max(3, int(round(total_px * 0.0012)))
    min_hole = max(4, int(round(total_px * 0.0018)))

    b0_list: list[int] = []
    b1_list: list[int] = []
    chi_list: list[int] = []

    for tau in filtration_thresholds:
        b0, b1 = compute_betti_numbers_2d(
            cropped >= tau,
            min_component_pixels=min_comp,
            min_hole_pixels=min_hole,
        )
        b0_list.append(b0)
        b1_list.append(b1)
        chi_list.append(b0 - b1)

    c_b0, c_b1 = compute_betti_numbers_2d(
        cropped >= canonical_threshold,
        min_component_pixels=min_comp,
        min_hole_pixels=min_hole,
    )
    ink_ratio = float(np.mean(cropped >= canonical_threshold))

    return TopologicalSignature(
        beta_0=c_b0,
        beta_1=c_b1,
        euler_characteristic=c_b0 - c_b1,
        euler_curve=tuple(chi_list),
        beta_0_curve=tuple(b0_list),
        beta_1_curve=tuple(b1_list),
        ink_mass_ratio=ink_ratio,
    )


def render_counterfactual_glyph_patch(
    text: str,
    target_height: int = 96,
    padding: int = 10,
) -> np.ndarray:
    """
    Synthetically renders the VLM's predicted string `text` into a clean canonical ink darkness
    patch tilde{I}(hat{y}) so we can close the pixel/topology verification loop.
    """
    clean_text = (text or "").strip()
    if not clean_text:
        return np.zeros((target_height, target_height), dtype=np.float32)

    font_size = max(32, int(target_height * 0.72))
    font = None
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf", "calibri.ttf"):
        try:
            font = ImageFont.truetype(candidate, font_size)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()

    dummy = Image.new("L", (16, 16), color=255)
    d_draw = ImageDraw.Draw(dummy)
    bbox = d_draw.textbbox((0, 0), clean_text, font=font)
    tw = max(16, bbox[2] - bbox[0] + padding * 2)
    th = max(16, bbox[3] - bbox[1] + padding * 2)

    canvas = Image.new("L", (tw, th), color=255)
    draw = ImageDraw.Draw(canvas)
    draw.text((padding - bbox[0], padding - bbox[1]), clean_text, fill=0, font=font)

    arr = 1.0 - (np.asarray(canvas, dtype=np.float32) / 255.0)
    return crop_to_ink_bbox(arr, threshold=0.25, pad=4)


def wasserstein_1d_marginal(p: np.ndarray, q: np.ndarray, bins: int = 128) -> float:
    """
    Exact 1D Kantorovich-Rubinstein Wasserstein-1 distance W_1(mu, nu) on [0, 1]:
        W_1(mu, nu) = integral_0^1 |CDF_mu(t) - CDF_nu(t)| dt
    resampled onto a uniform `bins`-grid for scale invariance across resolutions.
    """
    p_flat = np.maximum(np.asarray(p, dtype=np.float64).ravel(), 0.0)
    q_flat = np.maximum(np.asarray(q, dtype=np.float64).ravel(), 0.0)

    if p_flat.sum() <= 1e-9 and q_flat.sum() <= 1e-9:
        return 0.0
    if p_flat.sum() <= 1e-9 or q_flat.sum() <= 1e-9:
        return 1.0

    # Interpolate densities onto common [0, 1] grid
    xp = np.linspace(0.0, 1.0, len(p_flat))
    xq = np.linspace(0.0, 1.0, len(q_flat))
    grid = np.linspace(0.0, 1.0, bins)

    p_interp = np.interp(grid, xp, p_flat)
    q_interp = np.interp(grid, xq, q_flat)

    p_prob = p_interp / max(p_interp.sum(), 1e-12)
    q_prob = q_interp / max(q_interp.sum(), 1e-12)

    cdf_p = np.cumsum(p_prob)
    cdf_q = np.cumsum(q_prob)
    return float(np.mean(np.abs(cdf_p - cdf_q)))


def verify_ink_topology_and_transport(
    observed_crop: Image.Image | np.ndarray,
    predicted_text: str,
) -> InkVerificationResult:
    """
    Closed-loop topological & optimal-transport verification comparing an observed high-DPI
    document ink patch I_(u*, v*) against the counterfactual rendered glyph tilde{I}(hat{y}).
    """
    obs_dark = crop_to_ink_bbox(to_ink_darkness(observed_crop), threshold=0.25, pad=4)
    ref_dark = render_counterfactual_glyph_patch(predicted_text, target_height=max(72, obs_dark.shape[0]))

    obs_sig = extract_topological_signature(obs_dark)
    ref_sig = extract_topological_signature(ref_dark)

    delta_b0 = obs_sig.beta_0 - ref_sig.beta_0
    delta_b1 = obs_sig.beta_1 - ref_sig.beta_1

    obs_chi = np.asarray(obs_sig.euler_curve, dtype=np.float64)
    ref_chi = np.asarray(ref_sig.euler_curve, dtype=np.float64)
    n_chars = max(1, len((predicted_text or "").strip()))
    euler_l1 = float(np.mean(np.abs(obs_chi - ref_chi))) / n_chars

    # Horizontal & vertical 1D ink projections
    wx = wasserstein_1d_marginal(obs_dark.sum(axis=0), ref_dark.sum(axis=0))
    wy = wasserstein_1d_marginal(obs_dark.sum(axis=1), ref_dark.sum(axis=1))

    # Normalized topological + transport anomaly score in [0, 1]
    loop_penalty = min(1.0, abs(delta_b1) / max(1.0, 0.5 * n_chars))
    comp_penalty = min(1.0, abs(delta_b0) / max(1.0, 0.6 * n_chars))
    transport_penalty = min(1.0, 3.2 * (0.65 * wx + 0.35 * wy))
    euler_penalty = min(1.0, 0.55 * euler_l1)

    composite = float(
        np.clip(
            0.38 * loop_penalty + 0.27 * comp_penalty + 0.20 * transport_penalty + 0.15 * euler_penalty,
            0.0,
            1.0,
        )
    )

    notes: list[str] = []
    if delta_b1 != 0:
        notes.append(
            f"1D loop mismatch: observed beta_1={obs_sig.beta_1} vs predicted '{predicted_text}' beta_1={ref_sig.beta_1} (Delta beta_1={delta_b1:+d})"
        )
    if delta_b0 != 0:
        notes.append(
            f"0D ink-island mismatch: observed beta_0={obs_sig.beta_0} vs predicted beta_0={ref_sig.beta_0} (Delta beta_0={delta_b0:+d}, e.g. decimal/minus/stamp)"
        )
    if wx > 0.065:
        notes.append(f"Horizontal Wasserstein-1 ink shift W_1={wx:.3f}")
    if not notes:
        notes.append(
            f"Ink topology verified (beta_0={obs_sig.beta_0}, beta_1={obs_sig.beta_1}, W_1={wx:.3f})"
        )

    return InkVerificationResult(
        predicted_text=predicted_text,
        observed_sig=obs_sig,
        rendered_sig=ref_sig,
        delta_beta_0=delta_b0,
        delta_beta_1=delta_b1,
        euler_l1_distance=euler_l1,
        wasserstein_x=wx,
        wasserstein_y=wy,
        composite_anomaly_score=composite,
        explanation="; ".join(notes),
    )
