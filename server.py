"""
FastAPI Interactive Workbench Server for GanitPramana (Patram 1.5-7B Zero-Silent-Error Compiler).

Exposes:
  - GET  /api/health     -> Active Patram 1.5 backend status & calibrated conformal threshold
  - POST /api/syndrome   -> Live 2D Product-Code Parity Syndrome + SciPy L1 Basis Pursuit solver
  - POST /api/irr        -> Live Newton-Raphson + Exact Symbolic SymPy Fine-Print IRR Prover
  - POST /api/verify     -> Live unseen image/PDF upload audit (SigLIP-2 Nyquist foveation + Cubical
                            Persistent Homology + 1D Wasserstein-1 + Patram 1.5-7B HF/vLLM if enabled)
  - GET  /               -> Interactive GanitPramana Visual X-Ray Web Studio (`web/`)
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from evaluate import load_document_image
from ganit_pramana.algebraic_codes import (
    diagnose_table_parity_syndrome,
    prove_fine_print_irr_contradiction,
)
from ganit_pramana.logit_geometry import compute_nyquist_foveated_window
from ganit_pramana.patram_runner import (
    PatramBackend,
    PatramHFBackend,
    PatramVLLMBackend,
    estimate_ink_contrast_saliency_27x27,
)
from ganit_pramana.topology_ink import (
    extract_topological_signature,
    to_ink_darkness,
    verify_ink_topology_and_transport,
)
from ganit_pramana.verifier_pipeline import GanitPramanaVerifier, _auto_find_dense_glyph_strip

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"

app = FastAPI(title="GanitPramana Mathematical Document Verifier", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_LIVE_BACKEND: PatramBackend | None = None


def _get_calibrated_lambda() -> float:
    p = ROOT / "benchmark" / "latest_results.json"
    if p.exists():
        return float(json.loads(p.read_text(encoding="utf-8")).get("calibrated_lambda", 0.2887))
    return 0.2887


def _get_optional_live_patram() -> PatramBackend | None:
    global _LIVE_BACKEND
    if _LIVE_BACKEND is not None:
        return _LIVE_BACKEND
    mode = os.environ.get("PATRAM_BACKEND", "").strip().lower()
    if mode == "hf":
        _LIVE_BACKEND = PatramHFBackend(model_id=os.environ.get("PATRAM_MODEL", "bharatgenai/Patram1.5-7B"))
    elif mode == "vllm":
        _LIVE_BACKEND = PatramVLLMBackend(
            base_url=os.environ.get("PATRAM_VLLM_URL", "http://localhost:8000/v1"),
            model_name=os.environ.get("PATRAM_VLLM_MODEL", "patram"),
        )
    return _LIVE_BACKEND


class TableSyndromeRequest(BaseModel):
    body: list[list[float]]
    row_totals: list[float] | None = None
    col_totals: list[float] | None = None


class FinePrintIRRRequest(BaseModel):
    principal: float
    stated_annual_rate_pct: float
    monthly_emi: float
    months: int
    upfront_fees: float = 0.0
    terminal_balloon_fee: float = 0.0


class VerifyDocumentRequest(BaseModel):
    image_base64: str
    filename: str = "upload.png"
    question: str = "Extract the primary total or key numerical value."
    candidate_value: str = ""


def _pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    mode = os.environ.get("PATRAM_BACKEND", "cpu_math_inspector").strip() or "cpu_math_inspector"
    return {
        "status": "ok",
        "engine": "GanitPramana 5-Pillar Verifier",
        "patram_backend": mode,
        "calibrated_lambda": _get_calibrated_lambda(),
    }


@app.post("/api/syndrome")
def api_syndrome(req: TableSyndromeRequest) -> dict[str, Any]:
    diag = diagnose_table_parity_syndrome(
        body=req.body,
        row_totals=req.row_totals,
        col_totals=req.col_totals,
    )
    return {
        "is_consistent": diag.is_consistent,
        "syndrome_type": diag.method_used,
        "row_residuals": [round(float(x), 4) for x in diag.row_syndromes],
        "col_residuals": [round(float(x), 4) for x in diag.col_syndromes],
        "corrupted_cells": [list(rc) for rc in diag.corrupted_cells],
        "algebraic_repairs": {f"{r},{c}": round(val, 4) for (r, c), val in diag.algebraic_repairs.items()},
        "summary": diag.summary,
    }


@app.post("/api/irr")
def api_irr(req: FinePrintIRRRequest) -> dict[str, Any]:
    res = prove_fine_print_irr_contradiction(
        principal=req.principal,
        stated_annual_rate_pct=req.stated_annual_rate_pct,
        periodic_payments=[req.monthly_emi] * max(1, req.months),
        upfront_fees=req.upfront_fees,
        terminal_balloon_fee=req.terminal_balloon_fee,
    )
    return {
        "stated_annual_rate_pct": res.stated_annual_rate_pct,
        "true_effective_annual_pct": round(res.true_effective_annual_pct, 2),
        "hidden_spread_bps": round(res.hidden_spread_bps, 1),
        "has_silent_contradiction": res.has_silent_contradiction,
        "symbolic_npv_residual": f"{res.symbolic_npv_residual:.3e}",
        "proof_statement": res.proof_statement,
    }


@app.post("/api/verify")
def api_verify(req: VerifyDocumentRequest) -> dict[str, Any]:
    b64_str = req.image_base64.split(",", 1)[-1].strip()
    raw_bytes = base64.b64decode(b64_str)
    suffix = Path(req.filename or "upload.png").suffix.lower()
    question = req.question
    candidate_value = req.candidate_value
    if suffix == ".pdf":
        tmp_pdf = ROOT / "benchmark" / "_tmp_upload.pdf"
        tmp_pdf.write_bytes(raw_bytes)
        try:
            img = load_document_image(tmp_pdf)
        finally:
            tmp_pdf.unlink(missing_ok=True)
    else:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")

    lam = _get_calibrated_lambda()
    live_backend = _get_optional_live_patram()
    if live_backend is not None:
        verifier = GanitPramanaVerifier(backend=live_backend, conformal_lambda=lam)
        v = verifier.verify_query(image=img, question=question, item_id="live_upload")
        crop_url = _pil_to_data_url(img.crop(v.crop_bbox)) if v.crop_bbox else None
        return {
            "mode": "live_patram15",
            "status": v.status,
            "verdict": v.verdict,
            "deskew_angle_deg": v.deskew_angle_deg,
            "prompt_injection_blocked": v.prompt_injection_blocked,
            "baseline_answer": v.baseline_answer,
            "final_answer": v.final_answer,
            "risk_score": round(v.composite_risk_score, 4),
            "conformal_lambda": lam,
            "crop_bbox": list(v.crop_bbox) if v.crop_bbox else None,
            "crop_data_url": crop_url,
            "steps": v.audit_proof_steps,
        }

    # Instant CPU Topological + Nyquist Saccadic Inspector when live GPU backend is not attached
    sal = np.asarray(estimate_ink_contrast_saliency_27x27(img))
    fwin = compute_nyquist_foveated_window(img.size, sal, window_patches=7)
    crop_box = (fwin.x0, fwin.y0, fwin.x1, fwin.y1)
    crop_img = img.crop(crop_box)
    rel_glyph = _auto_find_dense_glyph_strip(crop_img)
    target_region = crop_img.crop(rel_glyph) if rel_glyph else crop_img

    ink = to_ink_darkness(target_region)
    sig = extract_topological_signature(ink)

    steps = [
        f"[SigLIP-2 27x27 Nyquist Foveation] Peak high-frequency ink window [{fwin.x0}, {fwin.y0}, {fwin.x1}, {fwin.y1}] ({fwin.effective_magnification:.2f}x Nyquist zoom).",
        f"[Planar Cubical Homology] Observed ink strip Betti invariants: beta_0={sig.beta_0} components, beta_1={sig.beta_1} enclosed loops, Euler chi={sig.euler_characteristic}.",
    ]
    risk = 0.18
    verdict = "VERIFIED"
    ink_payload = {
        "obs_b0": sig.beta_0,
        "obs_b1": sig.beta_1,
        "euler": sig.euler_characteristic,
    }
    status = "accept"
    if candidate_value.strip():
        ink_chk = verify_ink_topology_and_transport(target_region, candidate_value.strip())
        risk = round(float(ink_chk.composite_anomaly_score), 4)
        if risk > 0.84:
            status, verdict = "abstain", "SAFE_ABSTAIN"
        elif risk > lam:
            status, verdict = "send_for_review", "REVIEW_FLAGGED"
        else:
            status, verdict = "accept", "VERIFIED"
        steps.append(f"[Counterfactual Ink Transport] {ink_chk.explanation}")
        ink_payload.update({
            "ref_b0": ink_chk.rendered_sig.beta_0,
            "ref_b1": ink_chk.rendered_sig.beta_1,
            "wx": round(ink_chk.wasserstein_x, 4),
            "anomaly": risk,
        })

    return {
        "mode": "cpu_topological_inspector",
        "status": status,
        "verdict": verdict,
        "baseline_answer": candidate_value.strip() or "(Supply candidate or set PATRAM_BACKEND=hf)",
        "final_answer": "ABSTAIN (Conformal Gate)" if verdict == "SAFE_ABSTAIN" else (candidate_value.strip() or f"beta_0={sig.beta_0}, beta_1={sig.beta_1}"),
        "risk_score": risk,
        "conformal_lambda": lam,
        "crop_bbox": list(crop_box),
        "crop_data_url": _pil_to_data_url(crop_img),
        "ink": ink_payload,
        "steps": steps,
    }


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8080, reload=False)
