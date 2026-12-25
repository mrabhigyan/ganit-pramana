"""Exports 5 representative BharatSilentBench scans + 128-item conformal calibration bundle for the Web Studio."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ganit_pramana.patram_runner import PatramTraceReplayBackend, normalize_extracted_value
from ganit_pramana.verifier_pipeline import GanitPramanaVerifier
BENCH = ROOT / "benchmark" / "data"
WEB_ASSETS = ROOT / "web" / "assets"
WEB_ASSETS.mkdir(parents=True, exist_ok=True)

manifest = [json.loads(ln) for ln in (BENCH / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
by_id = {m["item_id"]: m for m in manifest}

backend = PatramTraceReplayBackend(BENCH / "traces" / "patram15_traces.jsonl")
verifier = GanitPramanaVerifier(backend=backend, conformal_lambda=0.2887)

HERO_IDS = [
    "bsb_dec_12",  # Sub-pixel clinical decimal self-correction
    "bsb_tbl_12",  # 2D table parity syndrome ('8' -> '3') double-locked repair
    "bsb_stp_10",  # Heavy office rubber-stamp conformal safe abstention
    "bsb_irr_10",  # Predatory micro-loan 12% headline vs 39.74% true EAR proof
    "bsb_adv_05",  # Honest failure-mode stress case ('6' <-> '9' homeomorphic loop)
]

hero_cases = []
all_points = []

for it in manifest:
    img = Image.open(BENCH / it["image_path"]).convert("RGB")
    v = verifier.verify_query(
        image=img,
        question=it["question"],
        item_id=it["item_id"],
        target_crop_bbox=tuple(it["target_crop_bbox"]) if it.get("target_crop_bbox") else None,
        glyph_evidence_bbox=tuple(it["glyph_evidence_bbox"]) if it.get("glyph_evidence_bbox") else None,
        table_context=it.get("table_context"),
        loan_terms_context=it.get("loan_terms_context"),
    )

    should_abs = bool(it.get("should_abstain", False))
    gt = str(it["ground_truth"])
    base_abs = v.global_pass.explicit_abstained
    clean_final = v.final_answer.split("[TRUE EAR:")[0].strip()

    base_ok = base_abs if should_abs else ((not base_abs) and normalize_extracted_value(v.baseline_answer) == normalize_extracted_value(gt))
    # Potential correctness if NOT abstained by conformal gate (for dynamic alpha slider in browser!)
    cand_text = v.foveated_pass.raw_text if (v.verdict == "SELF_CORRECTED" and v.foveated_pass) else v.baseline_answer
    # Recompute raw candidate correctness when threshold varies dynamically
    raw_cand_ok = False if should_abs else (normalize_extracted_value(cand_text) == normalize_extracted_value(gt))
    if not should_abs and v.table_syndrome and not v.table_syndrome.is_consistent and v.table_syndrome.algebraic_repairs:
        rc = tuple(it["table_context"]["target_cell"])
        if rc in v.table_syndrome.algebraic_repairs and v.foveated_pass:
            if normalize_extracted_value(v.foveated_pass.raw_text) == normalize_extracted_value(gt):
                raw_cand_ok = True

    all_points.append({
        "id": it["item_id"],
        "cat": it["category"],
        "split": it["split"],
        "score": round(v.composite_risk_score, 5),
        "base_ok": bool(base_ok),
        "base_abs": bool(base_abs),
        "cand_ok": bool(raw_cand_ok),
        "native_abs": bool(v.global_pass.explicit_abstained),
        "should_abs": should_abs,
    })

    if it["item_id"] in HERO_IDS:
        dst_img = WEB_ASSETS / f"{it['item_id']}.png"
        shutil.copyfile(BENCH / it["image_path"], dst_img)
        if v.crop_bbox:
            crop_img = img.crop(v.crop_bbox)
            crop_img.save(WEB_ASSETS / f"{it['item_id']}_crop.png")
        hero_cases.append({
            "id": it["item_id"],
            "category": it["category"],
            "question": it["question"],
            "ground_truth": gt,
            "image": f"./assets/{it['item_id']}.png",
            "crop_image": f"./assets/{it['item_id']}_crop.png" if v.crop_bbox else None,
            "crop_bbox": list(v.crop_bbox) if v.crop_bbox else None,
            "glyph_bbox": it.get("glyph_evidence_bbox"),
            "verdict": v.verdict,
            "baseline_answer": v.baseline_answer,
            "final_answer": v.final_answer,
            "risk_score": round(v.composite_risk_score, 4),
            "global_top1": round(v.global_pass.greedy_top1_prob, 4),
            "latent_abs_prob": round(v.global_pass.latent_abstention_prob, 4),
            "abs_log_odds": round(v.global_pass.abstention_log_odds, 3),
            "renyi2": round(v.global_pass.max_renyi2_entropy, 3),
            "ink": {
                "obs_b0": v.ink_check.observed_sig.beta_0,
                "obs_b1": v.ink_check.observed_sig.beta_1,
                "ref_b0": v.ink_check.rendered_sig.beta_0,
                "ref_b1": v.ink_check.rendered_sig.beta_1,
                "delta_b0": v.ink_check.delta_beta_0,
                "delta_b1": v.ink_check.delta_beta_1,
                "wx": round(v.ink_check.wasserstein_x, 4),
                "anomaly": round(v.ink_check.composite_anomaly_score, 4),
                "note": v.ink_check.explanation,
            } if v.ink_check else None,
            "table_context": it.get("table_context"),
            "loan_terms": it.get("loan_terms_context"),
            "fine_print": {
                "stated_pct": v.fine_print_audit.stated_annual_rate_pct,
                "true_ear_pct": round(v.fine_print_audit.true_effective_annual_pct, 2),
                "spread_bps": round(v.fine_print_audit.hidden_spread_bps, 0),
                "residual": f"{v.fine_print_audit.symbolic_npv_residual:.2e}",
                "statement": v.fine_print_audit.proof_statement,
            } if v.fine_print_audit else None,
            "steps": v.audit_proof_steps,
        })

# Order hero_cases according to HERO_IDS
hero_cases.sort(key=lambda c: HERO_IDS.index(c["id"]))

bundle = {"hero_cases": hero_cases, "conformal_points": all_points}
(ROOT / "web" / "data_bundle.js").write_text(
    "window.GANIT_PRAMANA_DATA = " + json.dumps(bundle, indent=2, ensure_ascii=False) + ";\n",
    encoding="utf-8",
)
print(f"Exported {len(hero_cases)} hero cases and {len(all_points)} conformal points -> web/data_bundle.js")
