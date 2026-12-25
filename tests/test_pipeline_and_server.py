"""End-to-end integration tests for GanitPramana CLI (`evaluate.py`) and FastAPI Workbench (`server.py`)."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from server import app

ROOT = Path(__file__).resolve().parent.parent


def test_fastapi_health_and_static_ui() -> None:
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    home = client.get("/")
    assert home.status_code == 200
    assert "GanitPramana" in home.text


def test_fastapi_syndrome_and_irr_provers() -> None:
    client = TestClient(app)
    syn = client.post(
        "/api/syndrome",
        json={
            "body": [[15400, 9600, 4200], [8500, 115450, 7050], [6300, 5950, 3750]],
            "row_totals": [29200, 136000, 16000],
            "col_totals": [30200, 136000, 15000],
        },
    )
    assert syn.status_code == 200
    sdata = syn.json()
    assert sdata["is_consistent"] is False
    assert sdata["algebraic_repairs"]["1,1"] == 120450.0

    irr = client.post(
        "/api/irr",
        json={
            "principal": 50000,
            "stated_annual_rate_pct": 12.0,
            "monthly_emi": 4680,
            "months": 12,
            "upfront_fees": 3250,
        },
    )
    assert irr.status_code == 200
    idata = irr.json()
    assert idata["has_silent_contradiction"] is True
    assert idata["true_effective_annual_pct"] > 35.0


def test_fastapi_live_upload_cubical_inspector() -> None:
    client = TestClient(app)
    img = Image.new("RGB", (600, 360), (250, 250, 248))
    d = ImageDraw.Draw(img)
    d.text((220, 140), "808", fill=(12, 14, 18))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    resp = client.post(
        "/api/verify",
        json={
            "image_base64": b64,
            "filename": "unseen_scan.png",
            "question": "What is the printed number?",
            "candidate_value": "808",
        },
    )
    assert resp.status_code == 200
    vdata = resp.json()
    assert vdata["verdict"] in ("VERIFIED", "SAFE_ABSTAIN")
    assert "crop_data_url" in vdata


def test_evaluate_cli_external_judge_manifest(tmp_path: Path) -> None:
    # Verify unseen external judge manifest without a calibration split reuses frozen lambda_hat cleanly
    bench_manifest = ROOT / "benchmark" / "data" / "manifest.jsonl"
    first_three = [json.loads(ln) for ln in bench_manifest.read_text(encoding="utf-8").splitlines()[:3]]
    judge_rows = []
    for row in first_three:
        # Strip split so it mimics an external unseen judge manifest!
        abs_img = (ROOT / "benchmark" / "data" / row["image_path"]).resolve()
        judge_rows.append(
            {
                "item_id": row["item_id"],
                "image_path": str(abs_img),
                "question": row["question"],
                "ground_truth": row["ground_truth"],
            }
        )
    j_manifest = tmp_path / "judge_test.json"
    j_manifest.write_text(json.dumps(judge_rows, indent=2), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(ROOT / "evaluate.py"), "--custom-manifest", str(j_manifest)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert "GANIT-PRAMANA" in proc.stdout
    assert "N=3" in proc.stdout
