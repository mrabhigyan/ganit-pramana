# GanitPramana: Self-Verifying Mathematical Document Compiler & Fine-Print Contradiction X-Ray for BharatGen Patram 1.5-7B

**Author:** Abhigyan Kumar Singh (`@mrabhigyan` · `singhabhigyan007@gmail.com`) — Indratos® Research  
**Track:** Track 3 — Zero Silent Errors (*Patram Innovision Hackathon by BharatGen, DST & IIT Bombay*)  
**Model Backbone:** `bharatgenai/Patram1.5-7B` (`google/siglip2-so400m-patch14-384` + `allenai/Olmo-3-7B-Instruct`, Apache-2.0)

---

## 1. Problem & High-Stakes Sovereign Impact

Deploying sovereign Vision-Language Models (VLMs) across Indian clinical prescriptions, municipal procurement Bills of Quantities (BoQ), state warehouse vouchers, and micro-enterprise credit contracts fails primarily because of **silent errors**—outputs emitted with high apparent fluency that corrupt downstream decisions without human review:

1. **Nyquist Sub-Pixel Punctuation Aliasing:** `Patram 1.5-7B` encodes full pages through `SigLIP-2` (`384×384`, $27\times 27$ grid of $14\times 14$ patches). On a `1400×1800` scan ($3.6\times$ compression), a 2-pixel decimal point in `2.25 mg/kg` collapses below sub-patch contrast, causing greedy global VQA to emit `225`—a **100× clinical dosage error**.
2. **Greedy Masking of Latent Abstention under Blur & Stamps:** Under heavy office rubber-stamp occlusion, `Olmo-3-7B` often assigns $P(y_1^*) \approx 0.43$ to a guessed number while dispersing $P(\mathcal{V}_{\text{abs}}) \approx 0.35$ across abstention phrasings (`"I don't know"`, `"Unclear"`, `"Illegible"`). Argmax decoding discards the abstention subspace and hallucinates silently.
3. **Fine-Print Financial Contradictions:** Predatory micro-loan schedules print a compliant headline rate (`"12.0% p.a."`) while deducting upfront processing/insurance fees from principal and structuring monthly EMIs whose true compounded Effective Annual Rate ($\text{EAR}^*$) approaches `39.7%`. Standard OCR/VQA accurately transcribes `"12.0%"`—a **semantic silent error**.

---

## 2. Five-Pillar Mathematical Architecture on `Patram 1.5-7B`

`GanitPramana` wraps `bharatgenai/Patram1.5-7B` in a closed-loop mathematical verification compiler without fine-tuning weights:

- **Pillar I & II — Planar Cubical Persistent Homology & Wasserstein-1 Ink Optimal Transport:** For a normalized glyph darkness field $D : \Omega \to [0,1]$, excursion sets $\mathcal{B}_\tau = \{u \in \Omega : D(u) \ge \tau\}$ are analyzed via dual `(8, 4)`-connectivity (8-connected foreground ink paired with Alexander-dual 4-connected background cavities), computing exact Betti curves $(\beta_0(\tau), \beta_1(\tau))$ and Euler Characteristic $\chi(\tau) = \beta_0(\tau) - \beta_1(\tau)$. Counterfactual glyph re-rendering $\tilde{I}(\hat{y})$ tests topological invariance (`'2.25'` has $\beta_0=4$ vs `'225'` $\beta_0=3$; `'8'` has $\beta_1=2$ vs `'3'` $\beta_1=0$) alongside closed-form 1D Kantorovich–Rubinstein transport $W_1(\mu, \nu) = \int_0^1 |F_\mu(t) - F_\nu(t)|\,dt$.
- **Pillar III — 2D Product-Code Parity Syndromes & Symbolic `SymPy` IRR Prover:** Financial tables $Z \in \mathbb{R}^{R\times C}$ with printed row/column totals $(r, c)$ form a 2D linear product code with syndrome $s_{\text{row}} = \hat{Z}\mathbf{1}_C - r$ and $s_{\text{col}} = \hat{Z}^\top\mathbf{1}_R - c$. When $\operatorname{supp}(s_{\text{row}}) = \{i^*\}$, $\operatorname{supp}(s_{\text{col}}) = \{j^*\}$, and $(s_{\text{row}})_{i^*} = (s_{\text{col}})_{j^*} = \Delta$, single-cell corruption is uniquely localized and repaired via $Z_{i^*, j^*} = \hat{Z}_{i^*, j^*} - \Delta$ (with $L_1$ Basis Pursuit LP for sparse multi-cell syndromes). On credit contracts, safeguarded Newton–Raphson + exact `SymPy` rational arithmetic solves $\operatorname{NPV}(r^*) = (P - F_0) - \sum_{t=1}^T C_t(1+r^*)^{-t} = 0$ to prove hidden $\text{EAR}^* = (1+r^*)^{12}-1$ spreads $>150\text{ bps}$.
- **Pillar IV — `Olmo-3` Pre-Softmax Abstention Geometry & `OCR 3.0` Nyquist Foveation:** From pre-softmax decoder logits $z_t \in \mathbb{R}^{|\mathcal{V}|}$, we extract the latent abstention log-odds $\Lambda_{\text{abs}}(x) = \log(P(\mathcal{V}_{\text{abs}}) / P(y_1^*))$ and Rényi-2 collision entropy $H_2(p) = -\log\sum_v p_v^2$. High-frequency patch gradients on `SigLIP-2`'s $27\times 27$ grid (or `OCR 3.0` spatial grounding) localize a $\ge 3.5\times$ native-DPI crop queried with **`Patram 1.5` `OCR 3.0` Diplomatic Transcription** (instructed to abstain strictly on stamp/blur ambiguity rather than autocomplete from priors).
- **Pillar V — Distribution-Free Split-Conformal Risk Control:** Combining epistemic uncertainty, topological anomaly, parity residuals, and cross-scale disagreement into $S(X) \in [0, 1]$, we calibrate $\hat{\lambda}(\alpha)$ on $n=64$ calibration documents using the finite-sample Angelopoulos–Bates bound:
  $$\hat{\lambda}(\alpha) = \sup\left\{\lambda \in [0,1] : \frac{n}{n+1}\hat{R}_{\text{cal}}(\lambda) + \frac{1}{n+1} \le \alpha\right\} \implies \mathbb{E}\big[\text{SilentError}(X_{n+1}; \hat{\lambda})\big] \le \alpha.$$

---

## 3. Reproducible Evaluation (`python evaluate.py`) & Results

We construct **`BharatSilentBench`** ($N=128$ synthetic `1400×1800` Indian documents, 64 calibration / 64 held-out test, zero real PII) across 7 categories. Running `python evaluate.py` reproduces all tables and plots in `1.75s` (and supports `--backend hf`, `--backend vllm`, `--custom-manifest`, and `--docs-dir` for unseen judge documents):

| Held-Out Test Metric ($N = 64$, Target $\alpha = 3.50\%$, $\hat{\lambda} = 0.2887$) | Vanilla `Patram 1.5-7B` | `GanitPramana` (Ours) | Improvement |
| :--- | :---: | :---: | :---: |
| **Silent Error Rate (SER $\downarrow$, theorem bound $\le 3.08\%$)** | `53.12%` | **`1.56%`** | **34.0× reduction** |
| **Selective Accuracy on Answered Queries ($\uparrow$)** | `41.38%` | **`97.67%`** | **+56.29 pp** |
| **Autonomous Self-Corrected Decimal & Table Errors** | `0` | **`+18`** | `100%` decimal & BoQ parity fixed |
| **Hidden Fine-Print Loan IRR Traps Proven (`SymPy`)** | `0 / 10` | **`10 / 10 (100%)`** | Exact NPV residual $< 10^{-14}$ |
| **Automated Safe Coverage / AURC** | `90.62%` (unsafe) | **`67.19%`** (`AURC = 0.0796`) | `0.00%` SER on stamps & trick Qs |

---

## 4. Honest Account of Failures (Mathematical Kernels)

1. **Topological Homeomorphism (`{0, 6, 9, 4}` Loop Invariance — `1/64 = 1.56%` Test Error):** Planar Betti numbers are homeomorphism invariants; digits `'6'` and `'9'` both satisfy $(\beta_0=1, \beta_1=1, \chi=0)$ and identical horizontal projection profiles under $180^\circ$ rotation. In `homeomorphic_stress` (`bsb_adv_05`), heavy Gaussian blur causes both Global VQA and `3.5× OCR 3.0` to agree on `'9'` for `'6'` with low entropy ($S(X) = 0.059 \le \hat{\lambda}$), accounting for our single held-out silent error (`25.0%` SER on `n=4` adversarial homeomorphic stress vs `100.0%` vanilla).
2. **2D Product-Code Minimum Distance ($d_{\min} = 4$, Nullspace $\ker(H)$):** Any balanced $2\times 2$ error pattern $\begin{pmatrix}+\delta & -\delta\\ -\delta & +\delta\end{pmatrix} \in \ker(H)$ yields zero row and column syndromes ($s_{\text{row}}=0, s_{\text{col}}=0$). Parity alone cannot detect rank-1 balanced swaps without cross-scale `OCR 3.0` disagreement.
3. **Conformal Exchangeability Breakdown under Severe Covariate Shift:** Split-conformal risk guarantees rely on exchangeability between calibration and test distributions; extreme unseen scanner binarization shifts require importance-weighted conformal risk control.

---

## 5. Next Steps

1. **Directional Morse–Smale Persistent Homology:** Filtering ink complexes along vertical height $h : \Omega \to [0,1]$ distinguishes `'6'` (loop birth in lower half-plane) from `'9'` (loop birth in upper half-plane), collapsing the homeomorphic kernel.
2. **Indic Script Ligature Topology (`Devanagari` / `Tamil`):** Extending counterfactual glyph templates with *shirorekha*-aware horizontal baseline stripping for bilingual sovereign land and municipal ledgers.
3. **Likelihood-Ratio Weighted Conformal Calibration:** Online covariate-shift reweighting using `SigLIP-2` embedding density ratios for zero-human state deployment.
