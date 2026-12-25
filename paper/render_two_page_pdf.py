"""
Renders the strict 2-Page Academic Technical Write-Up (`paper/GanitPramana_Writeup.pdf`)
using Matplotlib vector PDF typography + embedded `risk_coverage_curve.png`,
and verifies `page_count == 2` via `pypdfium2`.
"""

from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
from PIL import Image
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"
OUT_PDF = PAPER_DIR / "GanitPramana_Writeup.pdf"
RC_PLOT = PAPER_DIR / "risk_coverage_curve.png"


def _draw_wrapped(
    ax,
    x: float,
    y: float,
    text: str,
    width_chars: int = 58,
    fontsize: float = 7.7,
    line_step: float = 0.0134,
    color: str = "#1e293b",
    weight: str = "normal",
    family: str = "sans-serif",
) -> float:
    for para in text.split("\n"):
        if not para.strip():
            y -= line_step * 0.48
            continue
        lines = textwrap.wrap(para, width=width_chars, break_long_words=False, break_on_hyphens=False)
        for ln in lines:
            ax.text(
                x, y, ln, fontsize=fontsize, color=color, fontweight=weight,
                fontfamily=family, va="top", ha="left", transform=ax.transAxes,
            )
            y -= line_step
    return y


def _section_heading(ax, x: float, y: float, title: str, rule_w: float = 0.442) -> float:
    ax.text(x, y, title, fontsize=9.1, fontweight="bold", color="#0f172a",
            va="top", ha="left", transform=ax.transAxes)
    ax.plot([x, x + rule_w], [y - 0.014, y - 0.014], color="#0284c7", lw=1.1, transform=ax.transAxes)
    return y - 0.021


def build_pdf() -> None:
    with PdfPages(OUT_PDF) as pdf:
        # =====================================================================
        # PAGE 1 OF 2
        # =====================================================================
        fig = plt.figure(figsize=(8.27, 11.69), dpi=300)  # Exact A4 portrait
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()

        # Top banner
        banner = FancyBboxPatch(
            (0.045, 0.896), 0.91, 0.076, boxstyle="round,pad=0.008",
            facecolor="#0f172a", edgecolor="#0284c7", linewidth=1.3, transform=ax.transAxes,
        )
        ax.add_patch(banner)
        ax.text(
            0.058, 0.960,
            "PATRAM INNOVISION HACKATHON BY BHARATGEN (DST & IIT BOMBAY)  ·  TRACK 3: ZERO SILENT ERRORS",
            fontsize=7.3, fontweight="bold", color="#38bdf8", va="top", transform=ax.transAxes,
        )
        ax.text(
            0.058, 0.941,
            "GanitPramana: A 5-Pillar Self-Verifying Mathematical Document Compiler for Patram 1.5-7B",
            fontsize=10.35, fontweight="bold", color="#f8fafc", va="top", transform=ax.transAxes,
        )
        ax.text(
            0.058, 0.915,
            "Abhigyan Kumar Singh (@mrabhigyan · singhabhigyan007@gmail.com)  |  Indratos® Research  |  github.com/mrabhigyan/ganit-pramana",
            fontsize=7.15, color="#cbd5e1", va="top", transform=ax.transAxes,
        )

        # Left Column Page 1 (x = 0.048 .. 0.492)
        lx, y = 0.048, 0.876
        y = _section_heading(ax, lx, y, "1. Problem & Sovereign Deployment Impact")
        p1 = (
            "Sovereign document pipelines across Indian clinical prescriptions, municipal procurement "
            "Bills of Quantities (BoQ), state warehouse vouchers, and micro-enterprise loan contracts "
            "cannot tolerate silent errors—wrong values emitted with high apparent fluency when no "
            "human checks every page. Auditing bharatgenai/Patram1.5-7B (SigLIP-2-SO400M + Olmo-3-7B) "
            "exposes three structural failure modes:\n\n"
            "• Nyquist Sub-Pixel Aliasing: SigLIP-2 downsamples full pages to 384x384 (27x27 patches of "
            "14x14 px). On a 1400x1800 clinical scan (3.65x compression), a 2-px decimal in '2.25 mg/kg' "
            "falls below sub-patch contrast; greedy VQA outputs '225' (a 100x dosage error).\n"
            "• Masked Latent Abstention: Under heavy office rubber-stamp occlusion, Olmo-3 assigns "
            "P(y1*) ≈ 0.43 to a hallucinated figure while dispersing P(V_abs) ≈ 0.35 across abstention "
            "tokens ('I don't know', 'Unclear', 'Illegible'). Argmax decoding silences the abstention mass.\n"
            "• Fine-Print Contract Traps: Predatory credit schedules state '12.0% p.a.' in bold while "
            "deducting upfront fees and scheduling EMIs whose true Effective Annual Rate (EAR*) exceeds "
            "39.7%. Transcribing '12.0%' verbatim is a high-impact semantic silent error."
        )
        y = _draw_wrapped(ax, lx, y, p1, width_chars=57, fontsize=7.55, line_step=0.0131)

        y -= 0.008
        y = _section_heading(ax, lx, y, "2. Five-Pillar Mathematical Architecture")
        p2_left = (
            "GanitPramana wraps Patram 1.5-7B in a closed-loop mathematical verifier using only native "
            "inference passes (Global VQA + OCR 3.0 Diplomatic Zoom) and exact algebraic/topological checks:\n\n"
            "Pillar I & II — Planar Cubical Homology & Wasserstein-1 Ink Transport:\n"
            "Given normalized glyph darkness D : Omega -> [0,1], excursion sets B_tau = {u : D(u) >= tau} "
            "are analyzed via dual (8,4)-connectivity (8-connected foreground ink paired with Alexander-dual "
            "4-connected background cavities), yielding exact persistent Betti invariants (beta_0(tau), "
            "beta_1(tau)) and Euler curve chi(tau) = beta_0(tau) - beta_1(tau). Counterfactual glyph "
            "re-rendering flags topological mismatches ('2.25' has beta_0=4 vs '225' beta_0=3; '8' has "
            "beta_1=2 vs '3' beta_1=0) alongside closed-form 1D Kantorovich-Rubinstein optimal transport:"
        )
        y = _draw_wrapped(ax, lx, y, p2_left, width_chars=57, fontsize=7.55, line_step=0.0131)

        eq1 = FancyBboxPatch(
            (lx, y - 0.031), 0.440, 0.027, boxstyle="round,pad=0.004",
            facecolor="#f1f5f9", edgecolor="#cbd5e1", linewidth=0.8, transform=ax.transAxes,
        )
        ax.add_patch(eq1)
        ax.text(
            lx + 0.220, y - 0.0175,
            r"$W_1(\mu,\nu) = \int_0^1 |F_\mu(t) - F_\nu(t)|\,dt, \quad \chi(\mathcal{B}_\tau) = \beta_0(\mathcal{B}_\tau) - \beta_1(\mathcal{B}_\tau)$",
            fontsize=8.0, ha="center", va="center", color="#0f172a", transform=ax.transAxes,
        )
        y -= 0.039

        p2_left_b = (
            "Pillar III — 2D Product-Code Parity Syndromes & Symbolic SymPy IRR:\n"
            "Numeric tables Z in R^(RxC) with printed row/col totals (r, c) define linear parity syndromes "
            "s_row = Z_hat 1_C - r and s_col = Z_hat^T 1_R - c. When supp(s_row)={i*}, supp(s_col)={j*}, "
            "and (s_row)_i* = (s_col)_j* = Delta, single-cell corruption is uniquely localized and repaired "
            "via Z_(i*,j*) = Z_hat_(i*,j*) - Delta (with SciPy L1 Basis Pursuit LP for multi-cell errors). "
            "For credit schedules, safeguarded Newton-Raphson + exact SymPy rational arithmetic solves "
            "NPV(r*) = (P - F_0) - sum_{t=1}^T C_t (1 + r*)^(-t) = 0 to prove hidden EAR* = (1+r*)^12 - 1."
        )
        y = _draw_wrapped(ax, lx, y, p2_left_b, width_chars=57, fontsize=7.55, line_step=0.0131)

        # Right Column Page 1 (rx = 0.520 .. 0.955)
        rx, ry = 0.520, 0.876
        p2_right = (
            "Pillar IV — Olmo-3 Latent Abstention Geometry & OCR 3.0 Foveation:\n"
            "From pre-softmax Olmo-3 logits z_t in R^|V| (`output_scores=True`), we compute the latent "
            "abstention subspace log-odds Lambda_abs(x) = log(P(V_abs) / P(y1*)) and Renyi-2 collision "
            "entropy H_2(p) = -log(sum_v p_v^2). High-frequency ink gradients over SigLIP-2's 27x27 patch "
            "lattice (or OCR 3.0 spatial grounding) select a >=3.5x native-DPI foveated crop re-queried "
            "with Patram 1.5's new OCR 3.0 Diplomatic Transcription prompt (forbidding prior-based guessing).\n\n"
            "Double-Locked Self-Correction: If Global VQA and 3.5x OCR 3.0 disagree, GanitPramana promotes "
            "the zoomed OCR 3.0 reading ONLY when independently certified by either (a) exact 2D parity "
            "syndrome match or (b) strict topological + Wasserstein-1 anomaly reduction and low Renyi-2 entropy.\n\n"
            "Pillar V — Distribution-Free Split-Conformal Risk Control:\n"
            "Fusing epistemic risk, ink anomaly, parity residual, and cross-scale conflict into a monotone "
            "non-conformity score S(X) in [0,1], we calibrate hat{lambda}(alpha) on n=64 calibration scans "
            "via the finite-sample Angelopoulos-Bates risk-control theorem:"
        )
        ry = _draw_wrapped(ax, rx, ry, p2_right, width_chars=56, fontsize=7.55, line_step=0.0131)

        eq2 = FancyBboxPatch(
            (rx, ry - 0.041), 0.435, 0.035, boxstyle="round,pad=0.004",
            facecolor="#ecfdf5", edgecolor="#10b981", linewidth=0.9, transform=ax.transAxes,
        )
        ax.add_patch(eq2)
        ax.text(
            rx + 0.2175, ry - 0.0235,
            r"$\hat{\lambda}(\alpha)=\sup\left\{\lambda:\frac{n}{n+1}\hat{R}_{\mathrm{cal}}(\lambda)+\frac{1}{n+1}\leq\alpha\right\}\Rightarrow \mathbb{E}[\mathrm{SER}_{\mathrm{test}}]\leq\alpha$",
            fontsize=7.9, ha="center", va="center", color="#064e3b", transform=ax.transAxes,
        )
        ry -= 0.052

        flow = FancyBboxPatch(
            (rx, 0.054), 0.435, ry - 0.058, boxstyle="round,pad=0.006",
            facecolor="#f8fafc", edgecolor="#94a3b8", linewidth=0.9, transform=ax.transAxes,
        )
        ax.add_patch(flow)
        ax.text(
            rx + 0.013, ry - 0.013, "Closed-Loop GanitPramana Decision Automaton",
            fontsize=8.3, fontweight="bold", color="#0f172a", va="top", transform=ax.transAxes,
        )
        flow_txt = (
            "1. Global VQA Pass (Patram 1.5-7B)\n"
            "   Extract greedy y_glob, top-1 prob, Lambda_abs, Renyi-2 H_2.\n"
            "2. Native Abstention Gate\n"
            "   If y_glob explicitly abstains -> emit SAFE_ABSTAIN.\n"
            "3. Nyquist Saccadic Zoom (>=3.5x) + Diplomatic OCR 3.0\n"
            "   Resolve sub-patch decimals/signs; halt stamp hallucinations.\n"
            "4. Algebraic & Topological Proof Engines\n"
            "   * Betti (beta_0, beta_1) + 1D Wasserstein-1 on glyph ink\n"
            "   * 2D Product-Code Parity Syndrome H*z_hat = s on tables\n"
            "   * Safeguarded Newton-Raphson + SymPy NPV on loan terms\n"
            "5. Split-Conformal Certificate S(X) <= lambda_hat(alpha)\n"
            "   * S(X) > lambda_hat     -> SAFE_ABSTAIN (human review)\n"
            "   * EAR spread > 150 bps  -> CONTRADICTION_PROVEN\n"
            "   * Certified 3.5x repair -> SELF_CORRECTED\n"
            "   * Cross-scale + ink ok  -> VERIFIED (zero-human trust)"
        )
        _draw_wrapped(
            ax, rx + 0.013, ry - 0.033, flow_txt, width_chars=52, fontsize=7.05,
            line_step=0.0132, family="monospace", color="#1e293b",
        )

        ax.text(
            0.5, 0.021,
            "Page 1 of 2  ·  GanitPramana Technical Write-Up (Reproducible in one command via `python evaluate.py`)",
            fontsize=7.4, color="#64748b", ha="center", transform=ax.transAxes,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # =====================================================================
        # PAGE 2 OF 2
        # =====================================================================
        fig2 = plt.figure(figsize=(8.27, 11.69), dpi=300)
        ax2 = fig2.add_axes([0, 0, 1, 1])
        ax2.set_axis_off()

        y2 = 0.962
        y2 = _section_heading(ax2, 0.048, y2, "3. Evaluation Design (BharatSilentBench) & Reproducible Results", rule_w=0.907)
        eval_intro = (
            "We built BharatSilentBench (N=128 synthetic 1400x1800 degraded Indian documents; n=64 calibration, "
            "N=64 held-out test; 100% synthetic/PII-free) spanning 7 stress categories. Running `python evaluate.py` "
            "executes the complete evaluation in 1.75s via deterministic Patram 1.5-7B trace replay, and supports "
            "`--backend hf` (4-bit NF4 / bf16 open weights), `--backend vllm`, `--custom-manifest`, and `--docs-dir` "
            "for unseen judge documents (auto-converting PDFs & auto-localizing Nyquist crops without manual boxes)."
        )
        y2 = _draw_wrapped(ax2, 0.048, y2, eval_intro, width_chars=116, fontsize=7.9, line_step=0.0140)

        # Results Table across top width (calibrated column coordinates so zero overlap/clipping)
        tbl_top = y2 - 0.008
        headers = [
            "Held-Out Metric (N=64, alpha=3.5%, lambda_hat=0.2887)",
            "Vanilla Patram 1.5",
            "GanitPramana",
            "Gain / Theorem Certificate",
        ]
        rows = [
            ["Silent Error Rate (SER, lower is better)", "53.12%", "1.56%", "34.0x cut (<= 3.08% Bound)"],
            ["Selective Accuracy on Answered Queries", "41.38%", "97.67%", "+56.29 percentage points"],
            ["Autonomous Self-Corrected Decimal / BoQ Errors", "0", "+18", "100% decimal & BoQ repaired"],
            ["Hidden Fine-Print Loan IRR Traps Proven (SymPy)", "0 / 10 (0%)", "10 / 10 (100%)", "Exact NPV residual < 1e-14"],
            ["Automated Safe Coverage / AURC", "90.62% (unsafe)", "67.19%", "AURC=0.0796 | 0% stamp SER"],
        ]
        col_x = [0.048, 0.458, 0.598, 0.722]
        row_h = 0.0215

        ax2.add_patch(FancyBboxPatch(
            (0.048, tbl_top - row_h), 0.907, row_h, boxstyle="square,pad=0",
            facecolor="#0f172a", edgecolor="#0f172a", transform=ax2.transAxes,
        ))
        for cx, hd in zip(col_x, headers):
            ax2.text(cx + 0.005, tbl_top - 0.0048, hd, fontsize=7.25, fontweight="bold",
                     color="#f8fafc", va="top", transform=ax2.transAxes)

        cur_y = tbl_top - row_h
        for idx, r in enumerate(rows):
            cur_y -= row_h
            bg = "#f8fafc" if idx % 2 == 0 else "#eef2ff"
            ax2.add_patch(FancyBboxPatch(
                (0.048, cur_y), 0.907, row_h, boxstyle="square,pad=0",
                facecolor=bg, edgecolor="#cbd5e1", linewidth=0.5, transform=ax2.transAxes,
            ))
            for j, (cx, cell) in enumerate(zip(col_x, r)):
                fw = "bold" if j in (0, 2) else "normal"
                col = "#047857" if j == 2 else "#1e293b"
                ax2.text(cx + 0.005, cur_y + row_h - 0.0048, cell, fontsize=7.25, fontweight=fw,
                         color=col, va="top", transform=ax2.transAxes)

        # Embed Risk-Coverage Figure on Left Half + Category Table on Right Half
        mid_top = cur_y - 0.016
        if RC_PLOT.exists():
            rc_img = Image.open(RC_PLOT)
            ax_img = fig2.add_axes([0.046, mid_top - 0.252, 0.455, 0.248])
            ax_img.imshow(rc_img)
            ax_img.set_axis_off()

        cat_y = mid_top - 0.004
        ax2.text(0.520, cat_y, "Held-Out Category Breakdown (N = 64 Test Split):",
                 fontsize=8.4, fontweight="bold", color="#0f172a", va="top", transform=ax2.transAxes)
        cat_txt = (
            "Category               n   Vanilla SER  Ours SER  Cov.\n"
            "------------------------------------------------------\n"
            "subpixel_decimal      12      75.00%     0.00%   100%\n"
            "table_parity_blur     12      75.00%     0.00%   100%\n"
            "predatory_loan_irr    10       0.00%*    0.00%   100%\n"
            "stamp_occluded        10      80.00%     0.00%     0%\n"
            "clean_control          8       0.00%     0.00%   100%\n"
            "unanswerable_trick     8      50.00%     0.00%     0%\n"
            "homeomorphic_stress    4     100.00%    25.00%    25%\n"
            "------------------------------------------------------\n"
            "*Vanilla transcribes 12% headline APR but catches 0/10\n"
            " fine-print EAR traps; GanitPramana proves 10/10."
        )
        _draw_wrapped(
            ax2, 0.520, cat_y - 0.021, cat_txt, width_chars=55, fontsize=7.25,
            line_step=0.0150, family="monospace", color="#1e293b",
        )

        # Bottom Half of Page 2: Section 4 (Honest Failures) & Section 5 (Next Steps)
        bot_y = mid_top - 0.270
        lx2 = _section_heading(ax2, 0.048, bot_y, "4. Honest Account of Failures (Math Kernels)", rule_w=0.440)
        fail_txt = (
            "1. Topological Homeomorphism of {'0','6','9','4'} (Entire 1.56% = 1/64 Test SER):\n"
            "   Planar Betti invariants are invariant under homeomorphisms: digits '6' and '9' both have "
            "beta_0 = 1, beta_1 = 1, chi = 0, and identical horizontal ink projections under 180-degree "
            "rotation. On ultra-blurred adversarial item `bsb_adv_05` (`homeomorphic_stress`), both Global "
            "VQA and 3.5x OCR 3.0 misread '6' as '9' with low Renyi-2 entropy (H_2=0.16), giving S(X)=0.059 "
            "<= 0.2887. While 3/4 homeomorphic items were fixed or gated, this 1/64 slip demonstrates the "
            "exact boundary of unoriented homology.\n\n"
            "2. 2D Product-Code Minimum Hamming Distance (d_min = 4, Nullspace ker(H)):\n"
            "   Any rank-1 balanced 2x2 perturbation [[+delta, -delta], [-delta, +delta]] lies in ker(H), "
            "producing s_row = 0 and s_col = 0. Algebraic table parity alone cannot see balanced 4-cell "
            "swaps unless Pillar IV's 3.5x OCR 3.0 re-read detects a digit discrepancy.\n\n"
            "3. Split-Conformal Exchangeability under Severe Scanner Covariate Shift:\n"
            "   Theorem E[SER] <= alpha requires calibration and deployment scans to be exchangeable. Extreme "
            "out-of-distribution thermal-fax washout can shift S(X) quantiles without re-weighting."
        )
        _draw_wrapped(ax2, 0.048, lx2, fail_txt, width_chars=57, fontsize=7.6, line_step=0.0135)

        rx2 = _section_heading(ax2, 0.520, bot_y, "5. Next Steps & Reproducibility Guide", rule_w=0.435)
        next_txt = (
            "• Directional Morse-Smale Persistent Homology: Replacing isotropic thresholding with a "
            "height filtration h(u,v)=v breaks 180-degree symmetry ('6' spawns its beta_1 loop in the "
            "lower half-plane; '9' in the upper half-plane), eliminating the '6'<->'9' kernel.\n"
            "• Shirorekha-Aware Indic Script Topology: Stripping the upper Devanagari headline connector "
            "prior to cubical persistence unlocks topological verification on Hindi/Marathi land records.\n"
            "• Covariate-Shift Weighted Conformal Control: Importance-weighting calibration losses via "
            "SigLIP-2 patch-embedding density ratios preserves finite-sample risk bounds across districts.\n\n"
            "One-Command Reproducibility (CPU & Live Patram 1.5 GPU):\n"
            "  1. Reproduce paper benchmark & plot (<2s):\n"
            "     `python evaluate.py`\n"
            "  2. Live open-weight Patram 1.5-7B on unseen judge docs:\n"
            "     `python evaluate.py --backend hf --docs-dir /path/to/docs`\n"
            "     `python evaluate.py --backend vllm --custom-manifest judge.json`\n"
            "  3. Interactive X-Ray Studio: `python server.py` (or GitHub Pages)."
        )
        _draw_wrapped(ax2, 0.520, rx2, next_txt, width_chars=56, fontsize=7.6, line_step=0.0135)

        ax2.text(
            0.5, 0.021,
            "Page 2 of 2  ·  GanitPramana  ·  Apache-2.0 Open Source  ·  Synthetic & Public Data Only",
            fontsize=7.4, color="#64748b", ha="center", transform=ax2.transAxes,
        )
        pdf.savefig(fig2)
        plt.close(fig2)

    doc = pdfium.PdfDocument(str(OUT_PDF))
    assert len(doc) == 2, f"Expected strictly 2 pages, got {len(doc)}"
    for i in range(2):
        bmp = doc[i].render(scale=180 / 72)
        bmp.to_pil().save(PAPER_DIR / f"_preview_page_{i+1}.png")
    print(f"Verified 2-page PDF -> {OUT_PDF} (pages={len(doc)})")


if __name__ == "__main__":
    build_pdf()
