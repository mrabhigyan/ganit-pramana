# GanitPramana (गणित-प्रमाण)

**Self-Verifying Mathematical Document Compiler & Fine-Print Contradiction X-Ray for BharatGen `Patram 1.5-7B`**

> **Patram Innovision Hackathon by BharatGen (DST & IIT Bombay) — Track 3: Zero Silent Errors**  
> *"How do you make Patram's answers accurate enough to trust without a person checking each one?"*

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Backbone](https://img.shields.io/badge/Backbone-bharatgenai%2FPatram1.5--7B-0ea5e9)](https://huggingface.co/bharatgenai/Patram1.5-7B)
[![Silent Error Rate](https://img.shields.io/badge/Silent_Error_Rate-53.12%25_%E2%86%92_1.56%25-10b981)](#reproducible-results-one-command)
[![Live Studio](https://img.shields.io/badge/Live_X--Ray_Studio-GitHub_Pages-818cf8)](https://mrabhigyan.github.io/ganit-pramana/)

- **Live Interactive Visual X-Ray & Proof Studio:** [https://mrabhigyan.github.io/ganit-pramana/](https://mrabhigyan.github.io/ganit-pramana/)
- **2-Page Technical Research Write-Up (PDF & Markdown):** [`paper/GanitPramana_Writeup.pdf`](paper/GanitPramana_Writeup.pdf) · [`paper/GanitPramana_Writeup.md`](paper/GanitPramana_Writeup.md)
- **Author:** Abhigyan Kumar Singh ([@mrabhigyan](https://github.com/mrabhigyan) · `singhabhigyan007@gmail.com`) — Indratos® Research

---

## One-Command Reproducible Evaluation (Rubric: 50 / 100 Points)

```bash
pip install -r requirements.txt
python evaluate.py
```

`python evaluate.py` runs end-to-end in **`< 2 seconds` on any CPU** (using deterministic `Patram 1.5-7B` trace replay + live planar cubical homology, 1D Wasserstein-1 ink optimal transport, 2D parity syndrome triangulation, `SymPy` fine-print IRR proving, and Angelopoulos–Bates Split-Conformal calibration), printing the full held-out evaluation report and saving [`paper/risk_coverage_curve.png`](paper/risk_coverage_curve.png) + [`benchmark/latest_results.json`](benchmark/latest_results.json).

### Running Live `bharatgenai/Patram1.5-7B` on Unseen Judge Documents (GPU / vLLM)

Judges testing on **their own unseen images or PDFs** (zero bounding-box annotations needed — `GanitPramana` automatically renders PDFs at 220 DPI, computes `SigLIP-2` $27\times 27$ Nyquist saccadic foveation or `OCR 3.0` spatial grounding, segments glyph ink, parses structured tables/loan terms, and applies the frozen Split-Conformal gate $\hat{\lambda}$):

```bash
# 1. Single unseen image or PDF audit via HuggingFace open weights (auto 4-bit NF4 on <=16GB GPUs, bf16 on >=20GB GPUs)
HF_TOKEN=hf_xxx python evaluate.py --backend hf --image /path/to/unseen_doc.pdf --question "What is the Net Payable?"

# 2. Evaluate an entire unseen judge manifest (.jsonl, .json, or .csv with image_path, question, ground_truth)
HF_TOKEN=hf_xxx python evaluate.py --backend hf --custom-manifest /path/to/judge_manifest.json

# 3. Evaluate a raw folder of unseen judge scans/PDFs via BharatGen's official vLLM server
python evaluate.py --backend vllm --vllm-url http://localhost:8000/v1 --docs-dir /path/to/judge_docs/
```

---

## Why Vanilla VLMs Commit Catastrophic Silent Errors on Indian Documents

1. **Nyquist Sub-Pixel Punctuation Aliasing (`100×` Clinical Errors):** `Patram 1.5-7B` encodes full pages via `SigLIP-2` (`384×384`, $27\times 27$ patch-14 lattice). On a `1400×1800` clinical prescription ($3.65\times$ compression), a 2-px decimal point in `2.25 mg/kg` vanishes below sub-patch contrast, causing greedy global VQA to output `225`.
2. **Greedy Masking of `Olmo-3` Latent Abstention Subspace:** Under heavy office rubber-stamp occlusion, `Olmo-3-7B` often assigns $P(y_1^*) \approx 0.43$ to a hallucinated digit while dispersing $P(\mathcal{V}_{\text{abs}}) \approx 0.35$ across abstention tokens (`"I don't know"`, `"Unclear"`, `"Illegible"`). Argmax decoding hides this epistemic uncertainty.
3. **Fine-Print Financial Contradictions:** Predatory micro-loan contracts print `"12.0% p.a."` in bold while deducting upfront processing fees and scheduling monthly EMIs whose true compounded Effective Annual Rate ($\text{EAR}^*$) exceeds `39.7%`.

---

## Five-Pillar Mathematical Architecture

| Pillar | Mathematical Mechanism | Module | Silent Errors Eliminated |
| :--- | :--- | :--- | :--- |
| **I & II** | **Dual `(8, 4)` Planar Cubical Persistent Homology** ($\beta_0(\tau), \beta_1(\tau), \chi(\tau)$) + **1D Kantorovich–Rubinstein Wasserstein-1 Ink Transport** $W_1(\mu,\nu) = \int_0^1 \|F_\mu(t)-F_\nu(t)\|\,dt$ | [`ganit_pramana/topology_ink.py`](ganit_pramana/topology_ink.py) | Dropped decimal points (`2.25` $\beta_0=4$ vs `225` $\beta_0=3$), minus signs, loop hallucinations (`8` $\beta_1=2$ vs `3` $\beta_1=0$) |
| **III** | **2D Product-Code Linear Parity Syndromes** ($s_{\text{row}} = \hat{Z}\mathbf{1}-r, s_{\text{col}} = \hat{Z}^\top\mathbf{1}-c$ + `SciPy` $L_1$ Basis Pursuit LP) & **Safeguarded Newton–Raphson + `SymPy` Rational NPV Prover** | [`ganit_pramana/algebraic_codes.py`](ganit_pramana/algebraic_codes.py) | Single/sparse blurred BoQ table cells (algebraically triangulated & repaired) + hidden `39.7%` Effective Annual Rate loan traps |
| **IV** | **`Olmo-3-7B` Pre-Softmax Latent Abstention Log-Odds** $\Lambda_{\text{abs}}$ + Rényi-2 Entropy $H_2$ + **`SigLIP-2` $\ge 3.5\times$ Nyquist Saccadic Foveation** driving **`Patram 1.5` `OCR 3.0` Diplomatic Transcription** | [`ganit_pramana/logit_geometry.py`](ganit_pramana/logit_geometry.py) · [`ganit_pramana/patram_runner.py`](ganit_pramana/patram_runner.py) | Rubber-stamp hallucinations & sub-pixel clinical aliasing (Double-Locked Self-Correction) |
| **V** | **Finite-Sample Distribution-Free Split-Conformal Risk Control** (Angelopoulos–Bates Theorem: $\mathbb{E}[\text{SER}_{\text{test}}] \le \alpha$) | [`ganit_pramana/conformal_risk.py`](ganit_pramana/conformal_risk.py) | Provably bounds held-out Silent Error Rate below $\alpha$ (`VERIFIED`, `SELF_CORRECTED`, `SAFE_ABSTAIN`, `CONTRADICTION_PROVEN`) |

---

## Reproducible Results (`BharatSilentBench`, $N=128$ Synthetic Degraded Indian Scans)

| Held-Out Test Split ($N = 64$, Target $\alpha = 3.50\%$, Calibrated $\hat{\lambda} = 0.2887$) | Vanilla `Patram 1.5-7B` | `GanitPramana` | Certificate / Gain |
| :--- | :---: | :---: | :--- |
| **Silent Error Rate (SER $\downarrow$)** | `53.12%` | **`1.56%`** | **34.0× cut** (strictly $\le 3.08\%$ finite-sample bound) |
| **Selective Accuracy on Answered Queries ($\uparrow$)** | `41.38%` | **`97.67%`** | **+56.29 percentage points** |
| **Autonomous Self-Corrected Decimal / BoQ Errors** | `0` | **`+18`** | `100%` of `subpixel_decimal` & `table_parity_blur` fixed |
| **Hidden Fine-Print Loan IRR Traps Proven (`SymPy`)** | `0 / 10` | **`10 / 10 (100%)`** | Exact symbolic NPV residual $< 10^{-14}$ |
| **Automated Safe Coverage / AURC** | `90.62%` (unsafe) | **`67.19%`** | `AURC = 0.0796` · `0.00%` SER on stamps & unanswerable Qs |

![Split-Conformal Risk-Coverage Curve](paper/risk_coverage_curve.png)

---

## Honest Account of Failures (Mathematical Kernels)

1. **Topological Homeomorphism of `{'0', '6', '9', '4'}` (`1/64 = 1.56%` Held-Out Slip):** Planar Betti numbers are homeomorphism invariants—both `'6'` and `'9'` have $(\beta_0=1, \beta_1=1, \chi=0)$ and identical horizontal projection histograms under $180^\circ$ rotation. On adversarial item `bsb_adv_05` (`homeomorphic_stress`), heavy blur causes both Global VQA and `3.5× OCR 3.0` to output `'9'` for `'6'` with low Rényi-2 entropy ($S(X) = 0.059 \le 0.2887$). Directional Morse height filtrations $h(u,v)=v$ are our planned next step to break $180^\circ$ loop-height symmetry.
2. **2D Product-Code Minimum Hamming Distance ($d_{\min} = 4$, $\ker(H)$):** Any balanced $2\times 2$ error $\begin{pmatrix}+\delta & -\delta\\ -\delta & +\delta\end{pmatrix} \in \ker(H)$ yields zero row and column syndromes ($s_{\text{row}}=0, s_{\text{col}}=0$). You can test this exact kernel live in Tab 3 of our Web Studio!
3. **Covariate Shift Beyond Exchangeability:** Split-conformal risk bounds assume calibration/test exchangeability; extreme unseen thermal-fax washout requires importance-weighted conformal calibration.

---

## Interactive Workbench & Test Suite

```bash
# Run all 11 mathematical & FastAPI/CLI integration tests
pytest -q

# Launch local FastAPI + Visual X-Ray Workbench on http://127.0.0.1:8080
python server.py
```

### Data Ethics & Safety
100% of documents in `BharatSilentBench` (`benchmark/generate_bench.py`) are **programmatically synthesized** clinical, municipal procurement, warehouse, and micro-loan documents. **Zero real PII, Aadhaar, PAN, private bank statements, or real patient records are used anywhere.**
