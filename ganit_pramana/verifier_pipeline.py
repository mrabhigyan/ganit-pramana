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
    verdict: str  # "VERIFIED" | "SELF_CORRECTED" | "SAFE_ABSTAIN" | "CONTRADICTION_PROVEN"
    baseline_answer: str
    final_answer: str
    abstained: bool
    composite_risk_score: float
    conformal_threshold: float
    global_pass: PatramInferenceOutput
    foveated_pass: PatramInferenceOutput | None
    crop_bbox: tuple[int, int, int, int] | None
    ink_check: InkVerificationResult | None
    table_syndrome: TableSyndromeDiagnosis | None
    fine_print_audit: FinePrintAuditResult | None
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

    def __init__(self, backend: PatramBackend, conformal_lambda: float = 0.34) -> None:
        self.backend = backend
        self.conformal_lambda = conformal_lambda

    def verify_query(
        self,
        image: Image.Image,
        question: str,
        item_id: str = "doc_0",
        target_crop_bbox: tuple[int, int, int, int] | None = None,
        glyph_evidence_bbox: tuple[int, int, int, int] | None = None,
        table_context: dict[str, Any] | None = None,
        loan_terms_context: dict[str, Any] | None = None,
    ) -> VerificationVerdict:
        steps: list[str] = []

        # 1. Global VQA Pass on Full Document Page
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

        # If Patram 1.5 explicitly abstained at global pass, respect native abstention
        if g_out.explicit_abstained:
            steps.append("[Native Abstention] Patram 1.5 explicitly abstained on unanswerable/illegible query.")
            return VerificationVerdict(
                item_id=item_id,
                question=question,
                verdict="SAFE_ABSTAIN",
                baseline_answer=g_out.raw_text,
                final_answer="ABSTAIN (Unanswerable / Illegible)",
                abstained=True,
                composite_risk_score=0.95,
                conformal_threshold=self.conformal_lambda,
                global_pass=g_out,
                foveated_pass=None,
                crop_bbox=None,
                ink_check=None,
                table_syndrome=None,
                fine_print_audit=None,
                audit_proof_steps=steps,
            )

        # 2. Nyquist Saccadic Foveation (`>= 3x` High-DPI Crop) + `OCR 3.0` Diplomatic Re-Read
        if target_crop_bbox is not None:
            crop_box = target_crop_bbox
        else:
            grounded_box = _try_localize_unseen_bbox(self.backend, image, question, item_id)
            if grounded_box is not None:
                crop_box = grounded_box
            elif g_out.saliency_grid_27x27 is not None:
                fwin: FoveatedCropWindow = compute_nyquist_foveated_window(
                    image.size, np.asarray(g_out.saliency_grid_27x27), window_patches=7
                )
                crop_box = (fwin.x0, fwin.y0, fwin.x1, fwin.y1)
            else:
                W, H = image.size
                crop_box = (int(W * 0.15), int(H * 0.20), int(W * 0.85), int(H * 0.80))

        foveated_img = image.crop(crop_box)
        if glyph_evidence_bbox is None and self.backend.__class__.__name__ != "PatramTraceReplayBackend":
            rel_box = _auto_find_dense_glyph_strip(foveated_img)
            if rel_box is not None:
                glyph_evidence_bbox = (
                    crop_box[0] + rel_box[0],
                    crop_box[1] + rel_box[1],
                    crop_box[0] + rel_box[2],
                    crop_box[1] + rel_box[3],
                )

        if table_context is None and loan_terms_context is None:
            auto_tbl, auto_loan = _try_parse_unseen_structured_context(self.backend, image, question, item_id)
            if auto_tbl is not None:
                table_context = auto_tbl
            if auto_loan is not None:
                loan_terms_context = auto_loan
        f_out = self.backend.infer(
            image=foveated_img,
            prompt=build_ocr30_foveated_prompt(question),
            mode="ocr30_foveated",
            cache_key=f"{item_id}::ocr30_foveated",
        )
        fov_norm = normalize_extracted_value(f_out.raw_text)
        f_epi = _epistemic_score_from_output(f_out)

        # 3. 2D Coding-Theoretic Table Parity Syndrome Check (if table present on page)
        tbl_diag: TableSyndromeDiagnosis | None = None
        alg_predicted_str: str | None = None
        table_risk = 0.0
        if table_context is not None:
            tbl_diag = diagnose_table_parity_syndrome(
                body=table_context["body"],
                row_totals=table_context.get("row_totals"),
                col_totals=table_context.get("col_totals"),
            )
            steps.append(f"[Pillar III · 2D Parity Syndrome] {tbl_diag.summary}")
            target_rc = tuple(table_context["target_cell"]) if "target_cell" in table_context else None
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

        if f_out.explicit_abstained:
            # Diplomatic zoomed OCR 3.0 explicitly detected blur/stamp illegibility!
            scale_disagreement_risk = 0.88
            steps.append(
                "[Pillar IV · OCR 3.0 Saccadic Zoom] 3x Diplomatic OCR 3.0 detected severe stamp/blur degradation -> blocking global hallucination."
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
                glyph_crop = image.crop(glyph_evidence_bbox)
                ink_base = verify_ink_topology_and_transport(glyph_crop, base_norm)
                ink_fov = verify_ink_topology_and_transport(glyph_crop, fov_norm)
                if ink_fov.composite_anomaly_score + 0.08 < ink_base.composite_anomaly_score and f_epi < 0.42:
                    chosen_raw = f_out.raw_text
                    chosen_norm = fov_norm
                    self_corrected = True
                    scale_disagreement_risk = 0.08
                    steps.append(
                        f"[Topological Self-Correction] 3x OCR 3.0 ('{fov_norm}', anomaly={ink_fov.composite_anomaly_score:.2f}) "
                        f"resolves ink topology mismatch of global read ('{base_norm}', anomaly={ink_base.composite_anomaly_score:.2f})!"
                    )
                else:
                    scale_disagreement_risk = 0.78
                    steps.append(
                        f"[Cross-Scale Conflict] Global ('{base_norm}') != 3x OCR 3.0 ('{fov_norm}') without clean topological resolution."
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
            ink_res = verify_ink_topology_and_transport(image.crop(glyph_evidence_bbox), chosen_norm)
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

        # 7. Composite Non-Conformity Score S(X) in [0, 1] & Split-Conformal Risk Control Decision
        active_epi = f_epi if self_corrected else max(g_epi * 0.7 + f_epi * 0.3, f_epi if f_out.explicit_abstained else 0.0)
        composite_risk = float(
            np.clip(
                max(
                    scale_disagreement_risk,
                    table_risk,
                    0.42 * active_epi + 0.38 * ink_risk + 0.20 * scale_disagreement_risk,
                ),
                0.0,
                1.0,
            )
        )

        if composite_risk > self.conformal_lambda:
            verdict = "SAFE_ABSTAIN"
            final_ans = "ABSTAIN (Flagged by Conformal Risk Gate)"
            abstained = True
            steps.append(
                f"[Pillar V · Conformal Risk Gate] S(X)={composite_risk:.3f} > hat{{lambda}}={self.conformal_lambda:.3f} -> PROVABLE SAFE ABSTAIN."
            )
        elif fp_res is not None and fp_res.has_silent_contradiction:
            verdict = "CONTRADICTION_PROVEN"
            final_ans = f"{chosen_raw} [TRUE EAR: {fp_res.true_effective_annual_pct:.2f}% vs STATED {fp_res.stated_annual_rate_pct:.2f}%]"
            abstained = False
            steps.append(
                f"[Pillar V · Conformal Verified + Contradiction Alert] S(X)={composite_risk:.3f} <= {self.conformal_lambda:.3f}; Fine-print trap mathematically proven!"
            )
        elif self_corrected:
            verdict = "SELF_CORRECTED"
            final_ans = chosen_raw
            abstained = False
            steps.append(
                f"[Pillar V · Conformal Verified Self-Repair] S(X)={composite_risk:.3f} <= {self.conformal_lambda:.3f} -> SELF-CORRECTED '{g_out.raw_text}' -> '{chosen_raw}'."
            )
        else:
            verdict = "VERIFIED"
            final_ans = chosen_raw
            abstained = False
            steps.append(
                f"[Pillar V · Conformal Certificate] S(X)={composite_risk:.3f} <= hat{{lambda}}={self.conformal_lambda:.3f} -> ZERO-HUMAN VERIFIED."
            )

        return VerificationVerdict(
            item_id=item_id,
            question=question,
            verdict=verdict,
            baseline_answer=g_out.raw_text,
            final_answer=final_ans,
            abstained=abstained,
            composite_risk_score=composite_risk,
            conformal_threshold=self.conformal_lambda,
            global_pass=g_out,
            foveated_pass=f_out,
            crop_bbox=crop_box,
            ink_check=ink_res,
            table_syndrome=tbl_diag,
            fine_print_audit=fp_res,
            audit_proof_steps=steps,
        )
