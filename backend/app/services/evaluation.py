"""Evaluation metrics for AMI benchmarks: WER/CER (jiwer) and Collar-aware Hungarian DER."""

from __future__ import annotations

import re
from typing import Sequence

try:
    import jiwer
except ImportError:
    jiwer = None  # type: ignore[assignment]
import numpy as np
from scipy.optimize import linear_sum_assignment

FILLER_WORDS = {
    "uh",
    "um",
    "hmm",
    "mm",
    "mhm",
    "mm-hmm",
    "uh-huh",
    "ah",
    "eh",
    "oh",
}


def normalize_ami_text(text: str, strip_fillers: bool = False) -> str:
    """Normalize transcript text for fair ASR WER/CER evaluation."""
    cleaned = text.lower()
    cleaned = re.sub(r"\[.*?\]|\(.*?\)|<.*?>", " ", cleaned)
    cleaned = cleaned.replace("'", "")
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    tokens = cleaned.split()
    if strip_fillers:
        tokens = [t for t in tokens if t not in FILLER_WORDS]
    return " ".join(tokens)


def _levenshtein_rate(ref_seq: Sequence[str], hyp_seq: Sequence[str]) -> float:
    n, m = len(ref_seq), len(hyp_seq)
    if n == 0:
        return 0.0 if m == 0 else 1.0
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        r_item = ref_seq[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_item == hyp_seq[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m] / n


def compute_asr_metrics(reference_text: str, hypothesis_text: str) -> dict[str, float]:
    """Compute Word Error Rate (WER) and Character Error Rate (CER) via jiwer or exact Levenshtein fallback."""
    ref_norm = normalize_ami_text(reference_text, strip_fillers=True)
    hyp_norm = normalize_ami_text(hypothesis_text, strip_fillers=True)

    if not ref_norm:
        return {"wer": 0.0 if not hyp_norm else 1.0, "cer": 0.0 if not hyp_norm else 1.0}
    if not hyp_norm:
        return {"wer": 1.0, "cer": 1.0}

    if jiwer is not None:
        wer = float(jiwer.wer(ref_norm, hyp_norm))
        cer = float(jiwer.cer(ref_norm, hyp_norm))
    else:
        wer = float(_levenshtein_rate(ref_norm.split(), hyp_norm.split()))
        cer = float(_levenshtein_rate(list(ref_norm), list(hyp_norm)))
    return {
        "wer": round(wer, 4),
        "cer": round(cer, 4),
    }


def compute_der(
    ref_turns: Sequence[tuple[float, float, str]],
    hyp_turns: Sequence[tuple[float, float, str]],
    collar: float = 0.25,
    frame_step: float = 0.01,
) -> dict[str, float]:
    """
    Compute exact frame-level Diarization Error Rate (DER) with optimal Hungarian
    speaker mapping and forgiveness collar around reference turn boundaries.
    """
    if not ref_turns:
        return {
            "der": 0.0 if not hyp_turns else 1.0,
            "missed_speech_rate": 0.0,
            "false_alarm_rate": 0.0 if not hyp_turns else 1.0,
            "speaker_confusion_rate": 0.0,
        }

    max_time = max(
        max((t[1] for t in ref_turns), default=0.0),
        max((t[1] for t in hyp_turns), default=0.0),
    )
    if max_time <= 0.0:
        return {
            "der": 0.0,
            "missed_speech_rate": 0.0,
            "false_alarm_rate": 0.0,
            "speaker_confusion_rate": 0.0,
        }

    n_frames = int(np.ceil(max_time / frame_step)) + 1
    ref_speakers = sorted({s for _, _, s in ref_turns})
    hyp_speakers = sorted({s for _, _, s in hyp_turns})
    ref_idx_map = {s: i for i, s in enumerate(ref_speakers)}
    hyp_idx_map = {s: i for i, s in enumerate(hyp_speakers)}

    ref_active = np.zeros((n_frames, len(ref_speakers)), dtype=bool)
    hyp_active = np.zeros((n_frames, len(hyp_speakers)), dtype=bool)
    eval_mask = np.ones(n_frames, dtype=bool)

    for start, end, spk in ref_turns:
        s_f = max(0, int(round(start / frame_step)))
        e_f = min(n_frames, int(round(end / frame_step)))
        if e_f > s_f:
            ref_active[s_f:e_f, ref_idx_map[spk]] = True
        if collar > 0:
            half_c = int(round((collar / 2.0) / frame_step))
            eval_mask[max(0, s_f - half_c) : min(n_frames, s_f + half_c)] = False
            eval_mask[max(0, e_f - half_c) : min(n_frames, e_f + half_c)] = False

    for start, end, spk in hyp_turns:
        s_f = max(0, int(round(start / frame_step)))
        e_f = min(n_frames, int(round(end / frame_step)))
        if e_f > s_f:
            hyp_active[s_f:e_f, hyp_idx_map[spk]] = True

    ref_eval = ref_active[eval_mask]
    hyp_eval = hyp_active[eval_mask]

    ref_counts = ref_eval.sum(axis=1)
    hyp_counts = hyp_eval.sum(axis=1)
    total_ref_speech = float(ref_counts.sum())

    if total_ref_speech <= 0:
        return {
            "der": 0.0 if hyp_counts.sum() == 0 else 1.0,
            "missed_speech_rate": 0.0,
            "false_alarm_rate": 0.0 if hyp_counts.sum() == 0 else 1.0,
            "speaker_confusion_rate": 0.0,
        }

    # Build co-occurrence matrix between reference and hypothesis speakers
    co_matrix = ref_eval.astype(np.int32).T @ hyp_eval.astype(np.int32)
    row_ind, col_ind = linear_sum_assignment(-co_matrix)
    mapping = {int(c): int(r) for r, c in zip(row_ind, col_ind)}

    missed = float(np.maximum(0, ref_counts - hyp_counts).sum())
    false_alarm = float(np.maximum(0, hyp_counts - ref_counts).sum())

    # Correct speaker frames = mapped speaker matches on frames where both are active
    matched_frames = 0.0
    for f_idx in range(len(ref_eval)):
        if ref_counts[f_idx] == 0 or hyp_counts[f_idx] == 0:
            continue
        ref_set = set(np.where(ref_eval[f_idx])[0].tolist())
        hyp_mapped_set = {mapping[h] for h in np.where(hyp_eval[f_idx])[0].tolist() if h in mapping}
        matched_frames += len(ref_set & hyp_mapped_set)

    n_common = float(np.minimum(ref_counts, hyp_counts).sum())
    confusion = max(0.0, n_common - matched_frames)

    missed_rate = missed / total_ref_speech
    fa_rate = false_alarm / total_ref_speech
    conf_rate = confusion / total_ref_speech
    der = missed_rate + fa_rate + conf_rate

    return {
        "der": round(der, 4),
        "missed_speech_rate": round(missed_rate, 4),
        "false_alarm_rate": round(fa_rate, 4),
        "speaker_confusion_rate": round(conf_rate, 4),
    }
