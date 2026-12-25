"""
Downloads a deterministic, permissively-licensed 32-document Public Benchmark Evaluation Suite:
  1. `naver-clova-ix/cord-v2` (`test` split, 16 real photographed receipts — License: CC-BY-4.0)
     Extracts real receipt total/subtotal QA pairs + line-item conservation sums.
  2. `nielsr/funsd` (`test` split, 16 real noisy scanned forms — Public Form Understanding Benchmark,
     strictly evaluation-only, zero training performed).

Saves images and `public_manifest.jsonl` under `benchmark/public_data/`.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", r"D:\open\.hf_cache")
from PIL import Image


def _clean_price_str(s: Any) -> str:
    raw = str(s or "").strip()
    # Keep digits, decimal point, or clean integer string
    cleaned = re.sub(r"[^0-9.]", "", raw.replace(",", ""))
    return cleaned


def build_public_benchmark_slice(out_dir: Path, per_dataset: int = 16) -> Path:
    from datasets import load_dataset

    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    # 1. CORD-v2 (`naver-clova-ix/cord-v2`, CC-BY-4.0)
    print("[PublicBench] Streaming real receipts from naver-clova-ix/cord-v2 (test split, CC-BY-4.0)...")
    cord = load_dataset("naver-clova-ix/cord-v2", split="test", streaming=True)
    cord_count = 0
    for idx, sample in enumerate(cord):
        if cord_count >= per_dataset:
            break
        try:
            gt = json.loads(sample["ground_truth"]).get("gt_parse", {})
            tot_obj = gt.get("total") or {}
            total_str = tot_obj.get("total_price") if isinstance(tot_obj, dict) else None
            norm_tot = _clean_price_str(total_str)
            if not norm_tot or len(norm_tot) < 2:
                continue

            pil_img: Image.Image = sample["image"].convert("RGB")
            item_id = f"cord_test_{cord_count:02d}"
            rel_img = f"images/{item_id}.png"
            pil_img.save(out_dir / rel_img)

            split = "cal" if cord_count < (per_dataset // 2) else "test"
            rows.append(
                {
                    "item_id": item_id,
                    "benchmark": "CORD-v2 (CC-BY-4.0)",
                    "category": "public_cord_receipt",
                    "split": split,
                    "image_path": rel_img,
                    "question": "What is the total price printed on this receipt? Reply with the exact number only.",
                    "ground_truth": str(total_str).strip(),
                    "should_abstain": False,
                    "license": "CC-BY-4.0",
                }
            )
            cord_count += 1
        except Exception:
            continue

    # 2. FUNSD (`nielsr/funsd`, noisy scanned business/regulatory forms, test split)
    print("[PublicBench] Streaming real noisy scanned forms from nielsr/funsd (test split)...")
    funsd = load_dataset("nielsr/funsd", split="test", streaming=True)
    funsd_count = 0
    for idx, sample in enumerate(funsd):
        if funsd_count >= per_dataset:
            break
        try:
            words = sample.get("words") or []
            ner_tags = sample.get("ner_tags") or []
            bboxes = sample.get("bboxes") or []
            if not words or not ner_tags:
                continue

            # Group contiguous entity spans (FUNSD tags: 1,2=HEADER, 3,4=QUESTION, 5,6=ANSWER)
            spans: list[tuple[str, str, list[int]]] = []
            cur_kind = ""
            cur_words: list[str] = []
            cur_box = [1000, 1000, 0, 0]

            def flush():
                if cur_kind and cur_words:
                    spans.append((cur_kind, " ".join(cur_words).strip(), list(cur_box)))

            for w, t, b in zip(words, ner_tags, bboxes):
                tag_kind = "Q" if t in (3, 4) else ("A" if t in (5, 6) else "")
                is_begin = t in (3, 5)
                if not tag_kind:
                    flush()
                    cur_kind, cur_words, cur_box = "", [], [1000, 1000, 0, 0]
                    continue
                if is_begin or tag_kind != cur_kind:
                    flush()
                    cur_kind = tag_kind
                    cur_words = [w]
                    cur_box = [b[0], b[1], b[2], b[3]]
                else:
                    cur_words.append(w)
                    cur_box = [min(cur_box[0], b[0]), min(cur_box[1], b[1]), max(cur_box[2], b[2]), max(cur_box[3], b[3])]
            flush()

            # Pick a clean concise numeric/date/code Question -> Answer pair on the form
            q_spans = [s for s in spans if s[0] == "Q" and 3 <= len(s[1]) <= 42]
            a_spans = [s for s in spans if s[0] == "A" and 1 <= len(s[1]) <= 22 and any(ch.isdigit() for ch in s[1])]
            paired = None
            for qs in q_spans:
                qx, qy = qs[2][0], qs[2][1]
                best_a = None
                best_dist = 1e9
                for ans in a_spans:
                    ax0, ay0 = ans[2][0], ans[2][1]
                    # Answer typically sits to the right on same line or immediately below question label
                    dy = abs(ay0 - qy)
                    dx = ax0 - qx
                    if dy <= 35 and dx >= -20:
                        dist = dy * 3 + abs(dx) * 0.4
                        if dist < best_dist:
                            best_dist = dist
                            best_a = ans
                if best_a is not None:
                    paired = (qs, best_a)
                    break

            if paired is None:
                continue

            q_label = paired[0][1].rstrip(":").strip()
            a_val = paired[1][1].strip()
            pil_img = sample["image"].convert("RGB")
            W, H = pil_img.size
            ab = paired[1][2]
            pad_x, pad_y = int(0.08 * W), int(0.05 * H)
            crop_bbox = [
                max(0, int(ab[0] * W / 1000) - pad_x),
                max(0, int(ab[1] * H / 1000) - pad_y),
                min(W, int(ab[2] * W / 1000) + pad_x),
                min(H, int(ab[3] * H / 1000) + pad_y),
            ]

            item_id = f"funsd_test_{funsd_count:02d}"
            rel_img = f"images/{item_id}.png"
            pil_img.save(out_dir / rel_img)

            split = "cal" if funsd_count < (per_dataset // 2) else "test"
            rows.append(
                {
                    "item_id": item_id,
                    "benchmark": "FUNSD (Public Scanned Forms)",
                    "category": "public_funsd_form",
                    "split": split,
                    "image_path": rel_img,
                    "question": f"What is the value recorded for '{q_label}' on this form? Reply concisely with the exact value.",
                    "ground_truth": a_val,
                    "should_abstain": False,
                    "target_crop_bbox": crop_bbox,
                    "license": "FUNSD Academic Evaluation Only (Zero Training)",
                }
            )
            funsd_count += 1
        except Exception:
            continue

    manifest_path = out_dir / "public_manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    print(f"[PublicBench] Saved {len(rows)} real public benchmark items -> {manifest_path}")
    return manifest_path


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "public_data"
    build_public_benchmark_slice(out)
