"""
Pillar V: Distribution-Free Finite-Sample Split Conformal Risk Control (CRC) & Evaluation Metrics.

Mathematical Theorem (Angelopoulos, Bates, Fisch, Lei, Schuster — Conformal Risk Control):
------------------------------------------------------------------------------------------
Let {(X_i, Y_i)}_{i=1}^n be exchangeable calibration document queries and (X_{n+1}, Y_{n+1})
be an unseen test query (e.g., IIT Bombay judges' private evaluation set).
Each query receives a composite non-conformity / risk score S_i in [0, 1] fusing:
  - Latent Olmo-3 abstention log-odds & Rényi-2 entropy,
  - Cross-scale disagreement between global VQA and 3x Nyquist foveated OCR 3.0,
  - Planar cubical Betti mismatch (Delta beta_0, Delta beta_1) & Wasserstein-1 ink shift,
  - 2D coding-theoretic table syndrome discrepancy.

Define the thresholded selective predictor hat{f}_lambda(X):
  - Emit answer if S(X) <= lambda;
  - Provably ABSTAIN if S(X) > lambda.

Define the Silent-Error Loss L_i(lambda) in {0, 1}:
  L_i(lambda) = 1{ S_i <= lambda  AND  answer_i != Y_i }
  (Note: L_i(lambda) is monotonically non-decreasing in lambda in [0, 1] and bounded by B = 1!)

Choose the calibrated conformal threshold:
  hat{lambda}(alpha) = sup { lambda in [0, 1] : (1 / (n + 1)) * (sum_{i=1}^n L_i(lambda) + 1) <= alpha }
  (with hat{lambda}(alpha) = -inf, i.e., full abstention, if the set is empty, which occurs only
   if alpha < 1 / (n + 1)).

FINITE-SAMPLE GUARANTEE:
  For ANY data distribution P and ANY finite sample size n >= 1:
      E[ L_{n+1}(hat{lambda}(alpha)) ] <= alpha.
  That is, the expected Silent Error Rate on unseen documents is mathematically bounded by alpha!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ConformalCalibrationResult:
    """Calibrated Split-Conformal Risk Control state and finite-sample certificate."""

    target_alpha: float
    calibrated_lambda: float
    calibration_size: int
    empirical_cal_silent_error_rate: float
    finite_sample_upper_bound: float
    calibration_coverage: float
    feasible: bool


@dataclass(frozen=True)
class SelectiveBenchmarkMetrics:
    """Comprehensive Track 3 evaluation metrics (AURC, Silent Error Rate, Selective Accuracy, ECE)."""

    num_items: int
    raw_accuracy: float
    raw_silent_error_rate: float
    verified_silent_error_rate: float
    selective_accuracy_on_answered: float
    coverage: float
    abstention_rate: float
    self_correction_gains: int
    aurc: float
    ece: float
    accepted_share: float = 0.0
    human_review_share: float = 0.0
    explicit_abstain_share: float = 0.0


def calibrate_conformal_risk_threshold(
    risk_scores: Sequence[float],
    is_correct: Sequence[bool],
    already_abstained: Sequence[bool] | None = None,
    target_alpha: float = 0.02,
) -> ConformalCalibrationResult:
    """
    Computes the exact Angelopoulos-Bates Split Conformal Risk Control threshold hat{lambda}(alpha)
    guaranteeing E[SilentError(X_{n+1})] <= target_alpha.
    """
    scores = np.asarray(risk_scores, dtype=np.float64)
    correct = np.asarray(is_correct, dtype=bool)
    n = len(scores)
    if n == 0:
        raise ValueError("Calibration set cannot be empty.")

    abstained_base = (
        np.asarray(already_abstained, dtype=bool)
        if already_abstained is not None
        else np.zeros(n, dtype=bool)
    )

    min_achievable_bound = 1.0 / (n + 1.0)
    if target_alpha < min_achievable_bound:
        return ConformalCalibrationResult(
            target_alpha=float(target_alpha),
            calibrated_lambda=-1.0,
            calibration_size=n,
            empirical_cal_silent_error_rate=0.0,
            finite_sample_upper_bound=min_achievable_bound,
            calibration_coverage=0.0,
            feasible=False,
        )

    # Candidate grid includes 0, all distinct sorted scores, and 1.0
    candidates = np.unique(np.concatenate([[-1e-9, 0.0], np.sort(scores), [1.0]]))
    best_lambda = -1.0
    best_emp_ser = 0.0
    best_bound = min_achievable_bound
    best_cov = 0.0

    # Because L_i(lambda) is non-decreasing in lambda, scan ascending and take largest valid lambda!
    for lam in candidates:
        accepted = (scores <= lam) & (~abstained_base)
        silent_errors = accepted & (~correct)
        sum_loss = float(np.sum(silent_errors))
        upper_bound = (sum_loss + 1.0) / (n + 1.0)
        if upper_bound <= target_alpha + 1e-12:
            best_lambda = float(lam)
            best_emp_ser = sum_loss / n
            best_bound = upper_bound
            best_cov = float(np.mean(accepted))
        else:
            # Monotonicity implies no larger lambda can satisfy the bound
            break

    return ConformalCalibrationResult(
        target_alpha=float(target_alpha),
        calibrated_lambda=best_lambda,
        calibration_size=n,
        empirical_cal_silent_error_rate=best_emp_ser,
        finite_sample_upper_bound=best_bound,
        calibration_coverage=best_cov,
        feasible=best_lambda >= -1e-10,
    )


def compute_selective_metrics(
    risk_scores: Sequence[float],
    baseline_correct: Sequence[bool],
    baseline_abstained: Sequence[bool],
    repaired_correct: Sequence[bool],
    base_abstained: Sequence[bool],
    lambda_threshold: float,
    review_upper_lambda: float = 0.84,
    force_review_mask: Sequence[bool] | None = None,
) -> SelectiveBenchmarkMetrics:
    """
    Evaluates raw baseline vs GanitPramana conformal selective prediction:
      - Silent Error Rate (SER): fraction of ALL queries where system emits a non-abstaining WRONG answer.
      - Selective Accuracy: accuracy conditioned on emitting an answer.
      - AURC: exact trapezoidal Area Under Risk-Coverage Curve across all thresholds.
      - ECE: 10-bin Expected Calibration Error comparing confidence (1 - S) to empirical accuracy.
    """
    s = np.asarray(risk_scores, dtype=np.float64)
    b_corr = np.asarray(baseline_correct, dtype=bool)
    b_abs = np.asarray(baseline_abstained, dtype=bool)
    r_corr = np.asarray(repaired_correct, dtype=bool)
    r_abs = np.asarray(base_abstained, dtype=bool)

    N = len(s)
    if N == 0:
        raise ValueError("Evaluation set cannot be empty.")

    raw_acc = float(np.mean(b_corr & (~b_abs)))
    raw_ser = float(np.mean((~b_corr) & (~b_abs)))

    forced_rev = (
        np.asarray(force_review_mask, dtype=bool)
        if force_review_mask is not None
        else np.zeros(N, dtype=bool)
    )
    answered = (s <= lambda_threshold) & (~r_abs) & (~forced_rev)
    sent_to_person = (~answered) & (~r_abs) & ((s <= review_upper_lambda) | forced_rev)
    explicit_abs = (~answered) & (~sent_to_person)

    verified_silent_errs = answered & (~r_corr)
    verified_ser = float(np.mean(verified_silent_errs))
    cov = float(np.mean(answered))
    rev_share = float(np.mean(sent_to_person))
    abs_share = float(np.mean(explicit_abs))
    sel_acc = float(np.sum(answered & r_corr) / max(1, np.sum(answered)))
    self_gains = int(np.sum(r_corr & (~b_corr) & answered))

    # AURC: Sort by ascending risk score s
    order = np.argsort(s)
    err_sorted = (~r_corr[order]).astype(np.float64)
    cum_errors = np.cumsum(err_sorted)
    ks = np.arange(1, N + 1, dtype=np.float64)
    selective_risks = cum_errors / ks
    coverages = ks / N
    aurc = float(np.trapezoid(selective_risks, coverages)) if hasattr(np, "trapezoid") else float(np.trapz(selective_risks, coverages))

    # 10-bin ECE on confidence = 1 - risk_score
    conf = np.clip(1.0 - s, 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b_idx in range(10):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        in_bin = (conf >= lo) & (conf <= hi if b_idx == 9 else conf < hi)
        if np.any(in_bin):
            bin_acc = float(np.mean(r_corr[in_bin]))
            bin_conf = float(np.mean(conf[in_bin]))
            ece += (np.sum(in_bin) / N) * abs(bin_acc - bin_conf)

    return SelectiveBenchmarkMetrics(
        num_items=N,
        raw_accuracy=raw_acc,
        raw_silent_error_rate=raw_ser,
        verified_silent_error_rate=verified_ser,
        selective_accuracy_on_answered=sel_acc,
        coverage=cov,
        abstention_rate=1.0 - cov,
        self_correction_gains=self_gains,
        aurc=aurc,
        ece=float(ece),
        accepted_share=cov,
        human_review_share=rev_share,
        explicit_abstain_share=abs_share,
    )
