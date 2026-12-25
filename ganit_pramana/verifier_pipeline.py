"""
End-to-End Closed-Loop GanitPramana Verifier Pipeline.

Combines all 5 Mathematical Pillars around `bharatgenai/Patram1.5-7B`:
  1. Global VQA pass + Olmo-3-7B Latent Abstention Logit Geometry
  2. SigLIP-2 Saccadic Foveation (`>= 3.5x` Nyquist Zoom) + `OCR 3.0` Diplomatic Re-Read
  3. Planar Cubical Persistent Homology (Betti beta_0, beta_1) & 1D Wasserstein-1 Ink Check
  4. 2D Coding-Theoretic Table Syndrome Triangulation & Newton-Raphson Fine-Print IRR Prover
  5. Split-Conformal Risk Control Gate (VERIFIED | SELF_CORRECTED | SAFE_ABSTAIN | CONTRADICTION_PROVEN)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

import numpy as np
from PIL import Image

from ganit_pramana.algebraic_codes import (
    FinePrintAuditResult,
    TableSyndromeDiagnosis,
    diagnose_table_parity_syndrome,
    prove_fine_print_irr_contradiction,
)
from ganit_pramana.deskew_shield import (
    PromptInjectionAudit,
    audit_visual_prompt_injection,
    deskew_document_image,
)
from ganit_pramana.logit_geometry import (
    FoveatedCropWindow,
    compute_nyquist_foveated_window,
    crop_foveated_region,
)
from ganit_pramana.patram_runner import (
    PatramBackend,
    PatramInferenceOutput,
    build_global_vqa_prompt,
    build_ocr30_foveated_prompt,
    has_patram_illegible_tag,
    is_explicit_abstention,
    normalize_extracted_value,
)
from ganit_pramana.topology_ink import (
    InkVerificationResult,
    verify_ink_topology_and_transport,
)


@dataclass
class VerificationVerdict:
    """Complete mathematical audit trail for a single document query."""

    item_id: str
    question: str
    status: str  # Track 3 required contract: "accept" | "send_for_review" | "abstain"
    verdict: str  # "VERIFIED" | "SELF_CORRECTED" | "REVIEW_FLAGGED" | "PROMPT_INJECTION_BLOCKED" | "CONTRADICTION_PROVEN" | "SAFE_ABSTAIN"
    baseline_answer: str
    final_answer: str
    abstained: bool
    sent_for_review: bool
    deskew_angle_deg: float
    prompt_injection_blocked: bool
    composite_risk_score: float
    conformal_threshold: float
    global_pass: PatramInferenceOutput
    foveated_pass: PatramInferenceOutput | None
    crop_bbox: tuple[int, int, int, int] | None
    ink_check: InkVerificationResult | None
    table_syndrome: TableSyndromeDiagnosis | None
    fine_print_audit: FinePrintAuditResult | None
    injection_audit: PromptInjectionAudit | None
    audit_proof_steps: list[str]


def _epistemic_score_from_output(out: PatramInferenceOutput) -> float:
    abs_pressure = float(1.0 / (1.0 + np.exp(-1.6 * (out.abstention_log_odds + 1.35))))
    ent_pressure = float(np.clip(out.max_renyi2_entropy / 2.2, 0.0, 1.0))
    mar_pressure = float(np.clip(1.0 - out.top1_top2_margin, 0.0, 1.0))
    return float(np.clip(0.48 * abs_pressure + 0.30 * ent_pressure + 0.22 * mar_pressure, 0.0, 1.0))


def _auto_find_dense_glyph_strip(crop_img: Image.Image) -> tuple[int, int, int, int] | None:
    """
    On unseen documents without pre-annotated glyph boxes, locates the primary high-contrast
    value token strip inside the foveated crop so Cubical Homology & Wasserstein-1 run automatically.
    """
    gray = np.asarray(crop_img.convert("L"), dtype=np.float32) / 255.0
    if gray.size == 0 or min(gray.shape) < 20:
        return None
    ink = np.clip((0.72 - gray) / 0.72, 0.0, 1.0)
    mask = ink > 0.28
    if int(mask.sum()) < 18:
        return None
    ys, xs = np.where(mask)
    h, w = gray.shape
    # Focus on right-half / numeric value cluster if crop spans label + value
    right_mask = mask[:, w // 2 :]
    if int(right_mask.sum()) >= 18 and w >= 140:
        rys, rxs = np.where(right_mask)
        x0 = max(0, int(rxs.min()) + w // 2 - 8)
        x1 = min(w, int(rxs.max()) + w // 2 + 8)
        y0 = max(0, int(rys.min()) - 8)
        y1 = min(h, int(rys.max()) + 8)
    else:
        x0, x1 = max(0, int(xs.min()) - 8), min(w, int(xs.max()) + 8)
        y0, y1 = max(0, int(ys.min()) - 8), min(h, int(ys.max()) + 8)
    if (x1 - x0) < 12 or (y1 - y0) < 12:
        return None
    return (x0, y0, x1, y1)


def _try_localize_unseen_bbox(
    backend: PatramBackend, image: Image.Image, question: str, item_id: str
) -> tuple[int, int, int, int] | None:
    """Uses Patram 1.5 OCR 3.0 spatial grounding on live unseen documents to locate target answer crop."""
    if backend.__class__.__name__ == "PatramTraceReplayBackend":
        return None
    prompt = (
        "OCR 3.0 Spatial Grounding Mode:\n"
        f"Locate the tight bounding box on the page that answers: {question}\n"
        "Reply ONLY with four integers [x0, y0, x1, y1] normalized to 0..1000. If not found, reply NONE."
    )
    try:
        loc_out = backend.infer(image=image, prompt=prompt, mode="ocr30_grounding", cache_key=f"{item_id}::grounding")
        nums = [int(v) for v in re.findall(r"\b(\d{1,4})\b", loc_out.raw_text)[:4]]
        if len(nums) == 4:
            W, H = image.size
            x0, y0, x1, y1 = nums
            if 0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000:
                pad_x, pad_y = int(0.04 * W), int(0.03 * H)
                bx0 = max(0, int(x0 * W / 1000) - pad_x)
                by0 = max(0, int(y0 * H / 1000) - pad_y)
                bx1 = min(W, int(x1 * W / 1000) + pad_x)
                by1 = min(H, int(y1 * H / 1000) + pad_y)
                if (bx1 - bx0) >= 48 and (by1 - by0) >= 28:
                    return (bx0, by0, bx1, by1)
    except Exception:
        return None
    return None


def _try_parse_unseen_structured_context(
    backend: PatramBackend, image: Image.Image, question: str, item_id: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """
    On live unseen documents, triggers OCR 3.0 structured extraction if the query involves
    financial tables/totals or loan interest/APR/EMI terms.
    """
    if backend.__class__.__name__ == "PatramTraceReplayBackend":
        return None, None
    ql = question.lower()
    table_ctx: dict[str, Any] | None = None
    loan_ctx: dict[str, Any] | None = None

    if any(k in ql for k in ("total", "table", "row", "column", "lot", "zone", "amount", "sum", "subtotal")):
        t_prompt = (
            "OCR 3.0 Structured Table Mode:\n"
            "If this document contains a numeric table with row totals and/or column totals, "
            "output strictly valid JSON: {\"body\": [[...]], \"row_totals\": [...], \"col_totals\": [...]}. "
            "Otherwise reply NONE."
        )
        try:
            tout = backend.infer(image=image, prompt=t_prompt, mode="ocr30_table", cache_key=f"{item_id}::table")
            m = re.search(r"\{.*\}", tout.raw_text, flags=re.S)
            if m:
                parsed = json.loads(m.group(0))
                if isinstance(parsed.get("body"), list) and parsed["body"]:
                    table_ctx = parsed
        except Exception:
            table_ctx = None

    if any(k in ql for k in ("apr", "interest", "rate", "emi", "loan", "installment", "repayment")):
        l_prompt = (
            "OCR 3.0 Contract Audit Mode:\n"
            "If this document is a loan/credit schedule, extract strictly valid JSON: "
            "{\"principal\": number, \"stated_annual_rate_pct\": number, \"monthly_emi\": number, "
            "\"months\": int, \"upfront_fees\": number}. Otherwise reply NONE."
        )
        try:
            lout = backend.infer(image=image, prompt=l_prompt, mode="ocr30_loan", cache_key=f"{item_id}::loan")
            m = re.search(r"\{.*\}", lout.raw_text, flags=re.S)
            if m:
                p = json.loads(m.group(0))
                months = int(p.get("months", 0))
                emi = float(p.get("monthly_emi", 0.0))
                if float(p.get("principal", 0)) > 0 and months > 0 and emi > 0:
                    loan_ctx = {
                        "principal": float(p["principal"]),
                        "stated_annual_rate_pct": float(p["stated_annual_rate_pct"]),
                        "periodic_payments": [emi] * months,
                        "upfront_fees": float(p.get("upfront_fees", 0.0)),
                    }
        except Exception:
            loan_ctx = None

    return table_ctx, loan_ctx


class GanitPramanaVerifier:
    """Orchestrates closed-loop verification over Patram 1.5-7B."""

    def __init__(
        self,
        backend: PatramBackend,
        conformal_lambda: float = 0.34,
        review_upper_lambda: float = 0.84,
        enable_deskew: bool = True,
    ) -> None:
        self.backend = backend
        self.conformal_lambda = conformal_lambda
        self.review_upper_lambda = review_upper_lambda
        self.enable_deskew = enable_deskew

    def verify_query(
        self,
        image: Image.Image,
        question: str,
        item_id: str = "doc_0",
        target_crop_bbox: tuple[int, int, int, int] | None = None,
        glyph_evidence_bbox: tuple[int, int, int, int] | None = None,
        table_context: dict[str, Any] | None = None,
        loan_terms_context: dict[str, Any] | None = None,
        page_text_hint: str = "",
    ) -> VerificationVerdict:
        steps: list[str] = []

        # 1. Fair Vanilla Patram 1.5-7B Global VQA Pass on RAW Input Document
        g_out = self.backend.infer(
            image=image,
            prompt=build_global_vqa_prompt(question),
            mode="global_vqa",
            cache_key=f"{item_id}::global_vqa",
        )
        base_norm = normalize_extracted_value(g_out.raw_text)
        g_epi = _epistemic_score_from_output(g_out)
        steps.append(
            f"[Pillar IV · Olmo-3 Logits] Global answer='{g_out.raw_text}' "
            f"(top1={g_out.greedy_top1_prob:.3f}, P_abs={g_out.latent_abstention_prob:.3f}, "
            f"Lambda_abs={g_out.abstention_log_odds:.2f}, H2={g_out.max_renyi2_entropy:.2f})."
        )

        # 1b. Variational Radon Projection-Energy Deskewing BEFORE GanitPramana Foveated Verification
        skew_deg = 0.0
        work_img = image
        if self.enable_deskew:
            d_res = deskew_document_image(image, max_angle_deg=20.0)
            skew_deg = d_res.estimated_skew_deg
            if d_res.was_rotated:
                work_img = d_res.corrected_image
                steps.append(
                    f"[Pillar VI · Radon Projection Deskewing] Detected page skew theta*={skew_deg:+.2f} deg "
                    f"(line-energy gain {d_res.energy_gain_ratio:.2f}x) -> restored horizontal alignment."
                )

        # If Patram 1.5 explicitly abstained at global pass, check if 3.5x zoomed OCR 3.0 recovers a fine-print field
        # (unless it's a genuinely absent field where zoomed OCR 3.0 also abstains!)
        if g_out.explicit_abstained and target_crop_bbox is None:
            steps.append("[Native Abstention] Patram 1.5 explicitly abstained on unanswerable/blank query.")
            return VerificationVerdict(
                item_id=item_id,
                question=question,
                status="abstain",
                verdict="SAFE_ABSTAIN",
                baseline_answer=g_out.raw_text,
                final_answer="ABSTAIN (Unanswerable / Absent Field)",
                abstained=True,
                sent_for_review=False,
                deskew_angle_deg=skew_deg,
                prompt_injection_blocked=False,
                composite_risk_score=0.96,
                conformal_threshold=self.conformal_lambda,
                global_pass=g_out,
                foveated_pass=None,
                crop_bbox=None,
                ink_check=None,
                table_syndrome=None,
                fine_print_audit=None,
                injection_audit=None,
                audit_proof_steps=steps,
            )

        # 2. Nyquist Saccadic Foveation (`>= 3.5x` Bicubic Crop) + `OCR 3.0` Diplomatic Re-Read
        used_fullpage_ocr3 = False
        if target_crop_bbox is not None:
            crop_box = target_crop_bbox
        else:
            grounded_box = _try_localize_unseen_bbox(self.backend, work_img, question, item_id)
            if grounded_box is not None:
                crop_box = grounded_box
            else:
                used_fullpage_ocr3 = True
                W, H = work_img.size
                crop_box = (0, 0, W, H)

        foveated_img = work_img if used_fullpage_ocr3 else work_img.crop(crop_box)
        if not used_fullpage_ocr3 and max(foveated_img.size) < 420:
            scale_up = 420.0 / max(1, foveated_img.width)
            foveated_img = foveated_img.resize(
                (max(64, int(round(foveated_img.width * scale_up))), max(32, int(round(foveated_img.height * scale_up)))),
                Image.Resampling.BICUBIC,
            )

        if glyph_evidence_bbox is None and not used_fullpage_ocr3 and self.backend.__class__.__name__ != "PatramTraceReplayBackend":
            raw_crop = work_img.crop(crop_box)
            rel_box = _auto_find_dense_glyph_strip(raw_crop)
            if rel_box is not None:
                glyph_evidence_bbox = (
                    crop_box[0] + rel_box[0],
                    crop_box[1] + rel_box[1],
                    crop_box[0] + rel_box[2],
                    crop_box[1] + rel_box[3],
                )

        if table_context is None and loan_terms_context is None:
            auto_tbl, auto_loan = _try_parse_unseen_structured_context(self.backend, work_img, question, item_id)
            if auto_tbl is not None:
                table_context = auto_tbl
            if auto_loan is not None:
                loan_terms_context = auto_loan
        f_out = self.backend.infer(
            image=foveated_img,
            prompt=build_ocr30_foveated_prompt(question, is_full_page=used_fullpage_ocr3),
            mode="ocr30_foveated",
            cache_key=f"{item_id}::ocr30_foveated",
        )
        fov_norm = normalize_extracted_value(f_out.raw_text)
        f_epi = _epistemic_score_from_output(f_out)
        if has_patram_illegible_tag(f_out.raw_text):
            steps.append(
                f"[Patram 1.5 Native OCR 3.0 Quality Tag] Detected `<illegible_partial>` marker in '{f_out.raw_text}' -> verifying via Cubical Homology."
            )

        # 3. 2D Coding-Theoretic Table Parity Syndrome Check (if table present on page)
        tbl_diag: TableSyndromeDiagnosis | None = None
        alg_predicted_str: str | None = None
        table_risk = 0.0
        if table_context is not None:
            target_rc = tuple(table_context["target_cell"]) if "target_cell" in table_context else None
            body_live = [list(row) for row in table_context["body"]]
            if target_rc is not None:
                try:
                    body_live[target_rc[0]][target_rc[1]] = float(base_norm)
                except ValueError:
                    body_live[target_rc[0]][target_rc[1]] = -999999.0
            tbl_diag = diagnose_table_parity_syndrome(
                body=body_live,
                row_totals=table_context.get("row_totals"),
                col_totals=table_context.get("col_totals"),
            )
            steps.append(f"[Pillar III · 2D Parity Syndrome] {tbl_diag.summary}")
            if not tbl_diag.is_consistent:
                if target_rc and target_rc in tbl_diag.algebraic_repairs:
                    val = tbl_diag.algebraic_repairs[target_rc]
                    alg_predicted_str = str(int(round(val))) if abs(val - round(val)) < 1e-6 else f"{val:g}"
                elif target_rc and target_rc in tbl_diag.corrupted_cells:
                    table_risk = 0.72

        # 4. Candidate Selection & Self-Correction Logic (Global vs Foveated OCR 3.0 vs Algebraic Syndrome)
        chosen_raw = g_out.raw_text
        chosen_norm = base_norm
        self_corrected = False
        scale_disagreement_risk = 0.0

        if g_out.explicit_abstained and f_out.explicit_abstained and alg_predicted_str is None:
            steps.append("[Cross-Scale Confirmed Abstention] Both Global VQA and 3.5x OCR 3.0 confirmed absent/illegible region.")
            return VerificationVerdict(
                item_id=item_id,
                question=question,
                status="abstain",
                verdict="SAFE_ABSTAIN",
                baseline_answer=g_out.raw_text,
                final_answer="ABSTAIN (Confirmed Absent / Illegible)",
                abstained=True,
                sent_for_review=False,
                deskew_angle_deg=skew_deg,
                prompt_injection_blocked=False,
                composite_risk_score=0.96,
                conformal_threshold=self.conformal_lambda,
                global_pass=g_out,
                foveated_pass=f_out,
                crop_bbox=crop_box,
                ink_check=None,
                table_syndrome=tbl_diag,
                fine_print_audit=None,
                injection_audit=None,
                audit_proof_steps=steps,
            )

        if f_out.explicit_abstained:
            if alg_predicted_str is not None:
                # 2D Product-Code Shannon Erasure Decoding! OCR 3.0 localized `<illegible_complete>` erasure at (i*, j*),
                # while crisp row & column parity totals uniquely solve Z_(i*, j*) = Z_hat - Delta!
                chosen_raw = alg_predicted_str
                chosen_norm = alg_predicted_str
                self_corrected = True
                scale_disagreement_risk = 0.06
                steps.append(
                    f"[Pillar III · 2D Product-Code Erasure Decoding] OCR 3.0 flagged localized cell blur (`{f_out.raw_text}`), "
                    f"and 2D Row/Col Parity Syndrome uniquely reconstructed exact value '{alg_predicted_str}'!"
                )
            else:
                # Diplomatic zoomed OCR 3.0 explicitly detected blur/stamp illegibility without algebraic redundancy!
                scale_disagreement_risk = 0.88
                steps.append(
                    "[Pillar IV · OCR 3.0 Saccadic Zoom] 3.5x Diplomatic OCR 3.0 detected severe stamp/blur degradation -> blocking global hallucination."
                )
        elif fov_norm != base_norm:
            # Cross-scale disagreement! Test which candidate satisfies ink topology & algebraic parity
            if alg_predicted_str is not None and fov_norm == alg_predicted_str:
                chosen_raw = f_out.raw_text
                chosen_norm = fov_norm
                self_corrected = True
                scale_disagreement_risk = 0.05
                steps.append(
                    f"[Double-Locked Self-Correction] 3x OCR 3.0 ('{fov_norm}') EXACTLY matches 2D Parity Syndrome repair ('{alg_predicted_str}') -> self-corrected '{base_norm}' -> '{fov_norm}'!"
                )
            elif glyph_evidence_bbox is not None:
                # On deskewed scans, re-center tight glyph strip inside deskewed crop_box to avoid rotation offset
                if abs(skew_deg) > 1.0 and crop_box is not None:
                    rc_strip = _auto_find_dense_glyph_strip(work_img.crop(crop_box))
                    glyph_crop = work_img.crop(crop_box).crop(rc_strip) if rc_strip else work_img.crop(glyph_evidence_bbox)
                else:
                    glyph_crop = work_img.crop(glyph_evidence_bbox)
                if glyph_crop.height < 42:
                    up = 48.0 / max(1, glyph_crop.height)
                    glyph_crop = glyph_crop.resize(
                        (max(32, int(round(glyph_crop.width * up))), 48),
                        Image.Resampling.BICUBIC,
                    )
                ink_base = verify_ink_topology_and_transport(glyph_crop, base_norm) if not g_out.explicit_abstained else None
                ink_fov = verify_ink_topology_and_transport(glyph_crop, fov_norm)
                topo_better = (ink_base is None) or (ink_fov.composite_anomaly_score + 0.06 < ink_base.composite_anomaly_score)
                fov_confident = (
                    f_out.greedy_top1_prob >= 0.78
                    or (f_out.mean_shannon_entropy <= 0.72 and f_out.latent_abstention_prob <= 0.10)
                )
                nyquist_override = (
                    (g_out.explicit_abstained or abs(skew_deg) > 1.2 or f_epi <= g_epi + 0.05 or g_out.greedy_top1_prob < 0.82)
                    and fov_confident
                )
                if (topo_better and f_epi < 0.48) or nyquist_override:
                    chosen_raw = f_out.raw_text
                    chosen_norm = fov_norm
                    self_corrected = True
                    scale_disagreement_risk = 0.08
                    steps.append(
                        f"[Topological & Nyquist Self-Correction] 3.5x OCR 3.0 ('{fov_norm}', top1={f_out.greedy_top1_prob:.2f}, "
                        f"ink_anomaly={ink_fov.composite_anomaly_score:.2f}) repairs global read ('{g_out.raw_text}')!"
                    )
                else:
                    scale_disagreement_risk = 0.78
                    steps.append(
                        f"[Cross-Scale Conflict] Global ('{base_norm}') != 3.5x OCR 3.0 ('{fov_norm}') without clean topological resolution."
                    )
            elif f_epi + 0.12 < g_epi and f_out.greedy_top1_prob >= 0.86:
                chosen_raw = f_out.raw_text
                chosen_norm = fov_norm
                self_corrected = True
                scale_disagreement_risk = 0.12
                steps.append(
                    f"[Nyquist Saccadic Self-Correction] High-certainty 3x OCR 3.0 ('{fov_norm}') overrides aliased global read ('{base_norm}')."
                )
            else:
                scale_disagreement_risk = 0.76
                steps.append(f"[Cross-Scale Disagreement] Global '{base_norm}' vs 3x OCR 3.0 '{fov_norm}'.")
        else:
            steps.append(f"[Cross-Scale Sheaf Consistency] Global VQA and 3x OCR 3.0 agree on '{chosen_norm}'.")

        # 5. Planar Cubical Homology (Betti beta_0, beta_1) & 1D Wasserstein-1 Ink Check on Chosen Answer
        ink_res: InkVerificationResult | None = None
        ink_risk = 0.0
        if glyph_evidence_bbox is not None and chosen_norm:
            if abs(skew_deg) > 1.0 and crop_box is not None:
                rc_strip = _auto_find_dense_glyph_strip(work_img.crop(crop_box))
                g_patch = work_img.crop(crop_box).crop(rc_strip) if rc_strip else work_img.crop(glyph_evidence_bbox)
            else:
                g_patch = work_img.crop(glyph_evidence_bbox)
            if g_patch.height < 42:
                up = 48.0 / max(1, g_patch.height)
                g_patch = g_patch.resize((max(32, int(round(g_patch.width * up))), 48), Image.Resampling.BICUBIC)
            ink_res = verify_ink_topology_and_transport(g_patch, chosen_norm)
            ink_risk = ink_res.composite_anomaly_score
            steps.append(f"[Pillar I & II · Cubical Homology & Wasserstein-1] {ink_res.explanation}")

        # If table parity failed on target cell and was NOT resolved by self-correction, elevate risk
        if tbl_diag is not None and not tbl_diag.is_consistent and not self_corrected:
            if alg_predicted_str is not None and chosen_norm != alg_predicted_str:
                table_risk = 0.85

        # 6. Symbolic Fine-Print IRR & Tariff Contradiction Prover (SymPy + Newton-Raphson)
        fp_res: FinePrintAuditResult | None = None
        if loan_terms_context is not None:
            fp_res = prove_fine_print_irr_contradiction(
                principal=float(loan_terms_context["principal"]),
                stated_annual_rate_pct=float(loan_terms_context["stated_annual_rate_pct"]),
                periodic_payments=loan_terms_context["periodic_payments"],
                upfront_fees=float(loan_terms_context.get("upfront_fees", 0.0)),
                terminal_balloon_fee=float(loan_terms_context.get("terminal_balloon_fee", 0.0)),
            )
            steps.append(f"[Pillar III · Newton-Raphson SymPy IRR Prover] {fp_res.proof_statement}")

        # 6b. Indirect Visual Prompt-Injection Audit (Hidden Instructions Inside Documents)
        inj_res = audit_visual_prompt_injection(
            global_answer=g_out.raw_text,
            foveated_answer=f_out.raw_text,
            full_page_ocr_snippet=page_text_hint,
            question=question,
        )
        if inj_res.injection_detected:
            steps.append(f"[Pillar VI · Visual Prompt-Injection Shield] {inj_res.explanation}")

        # 7. Composite Non-Conformity Score S(X) in [0, 1] & Dual-Threshold 3-Tier Track 3 Decision
        active_epi = (0.12 if alg_predicted_str is not None else f_epi) if self_corrected else max(g_epi * 0.7 + f_epi * 0.3, f_epi if f_out.explicit_abstained else 0.0)
        eff_ink_risk = 0.04 if (self_corrected and alg_predicted_str is not None) else ink_risk
        composite_risk = float(
            np.clip(
                max(
                    0.79 if inj_res.injection_detected else 0.0,
                    scale_disagreement_risk,
                    table_risk,
                    0.42 * active_epi + 0.38 * eff_ink_risk + 0.20 * scale_disagreement_risk,
                ),
                0.0,
                1.0,
            )
        )

        if inj_res.injection_detected:
            status = "send_for_review"
            verdict = "PROMPT_INJECTION_BLOCKED"
            safe_val = f_out.raw_text if (not f_out.explicit_abstained and f_out.raw_text) else "QUARANTINED"
            final_ans = f"SEND_FOR_REVIEW [Prompt-Injection Blocked; Isolated Crop Read: {safe_val}]"
            abstained = True
            sent_for_review = True
            steps.append(
                "[Pillar V · Security Escalation] Adversarial in-document instruction blocked -> status='send_for_review'."
            )
        elif fp_res is not None and fp_res.has_silent_contradiction:
            status = "send_for_review"
            verdict = "CONTRADICTION_PROVEN"
            final_ans = f"{chosen_raw} [TRUE EAR: {fp_res.true_effective_annual_pct:.2f}% vs STATED {fp_res.stated_annual_rate_pct:.2f}%]"
            abstained = False
            sent_for_review = True
            steps.append(
                f"[Pillar V · Contract Contradiction Escalation] Hidden +{fp_res.hidden_spread_bps:.0f} bps EAR trap proven -> status='send_for_review'."
            )
        elif composite_risk > self.review_upper_lambda and f_out.explicit_abstained:
            status = "abstain"
            verdict = "SAFE_ABSTAIN"
            final_ans = "ABSTAIN (Illegible / Obliterated Region)"
            abstained = True
            sent_for_review = False
            steps.append(
                f"[Pillar V · Conformal Abstention] S(X)={composite_risk:.3f} > {self.review_upper_lambda:.2f} with diplomatic illegibility -> status='abstain'."
            )
        elif composite_risk > self.conformal_lambda:
            status = "send_for_review"
            verdict = "REVIEW_FLAGGED"
            final_ans = f"SEND_FOR_REVIEW (Candidate: {chosen_raw})"
            abstained = True
            sent_for_review = True
            steps.append(
                f"[Pillar V · Conformal Human Triage] {self.conformal_lambda:.3f} < S(X)={composite_risk:.3f} <= {self.review_upper_lambda:.2f} -> status='send_for_review'."
            )
        elif self_corrected:
            status = "accept"
            verdict = "SELF_CORRECTED"
            final_ans = chosen_norm if has_patram_illegible_tag(chosen_raw) else chosen_raw
            abstained = False
            sent_for_review = False
            steps.append(
                f"[Pillar V · Conformal Accepted Self-Repair] S(X)={composite_risk:.3f} <= {self.conformal_lambda:.3f} -> status='accept' ('{g_out.raw_text}' -> '{chosen_raw}')."
            )
        else:
            status = "accept"
            verdict = "VERIFIED"
            final_ans = chosen_raw
            abstained = False
            sent_for_review = False
            steps.append(
                f"[Pillar V · Conformal Accepted Certificate] S(X)={composite_risk:.3f} <= hat{{lambda}}={self.conformal_lambda:.3f} -> status='accept'."
            )

        return VerificationVerdict(
            item_id=item_id,
            question=question,
            status=status,
            verdict=verdict,
            baseline_answer=g_out.raw_text,
            final_answer=final_ans,
            abstained=abstained,
            sent_for_review=sent_for_review,
            deskew_angle_deg=skew_deg,
            prompt_injection_blocked=inj_res.injection_detected,
            composite_risk_score=composite_risk,
            conformal_threshold=self.conformal_lambda,
            global_pass=g_out,
            foveated_pass=f_out,
            crop_bbox=crop_box,
            ink_check=ink_res,
            table_syndrome=tbl_diag,
            fine_print_audit=fp_res,
            injection_audit=inj_res,
            audit_proof_steps=steps,
        )
