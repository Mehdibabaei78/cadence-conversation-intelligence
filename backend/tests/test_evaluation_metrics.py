"""Tests for AMI Evaluation metrics: WER/CER and Collar-aware Hungarian DER."""

from __future__ import annotations

from app.services.evaluation import compute_asr_metrics, compute_der


def test_asr_wer_and_cer() -> None:
    perfect = compute_asr_metrics("Hello, um, let's check the prototype!", "hello lets check the prototype")
    assert perfect["wer"] == 0.0
    assert perfect["cer"] == 0.0

    noisy = compute_asr_metrics("we need four buttons on the remote", "we need two buttons on remote")
    assert 0.1 < noisy["wer"] < 0.5
    assert 0.0 < noisy["cer"] < 0.4


def test_der_permutation_invariance_and_collar() -> None:
    ref = [
        (0.0, 3.0, "PM"),
        (3.2, 6.0, "ID"),
        (6.2, 9.0, "PM"),
    ]
    # Exact same turns with permuted speaker labels should yield 0.0 DER!
    hyp_permuted = [
        (0.0, 3.0, "SPEAKER_01"),
        (3.2, 6.0, "SPEAKER_00"),
        (6.2, 9.0, "SPEAKER_01"),
    ]
    res = compute_der(ref, hyp_permuted, collar=0.25)
    assert res["der"] == 0.0
    assert res["speaker_confusion_rate"] == 0.0

    # Confused middle turn should yield ~1/3 confusion
    hyp_confused = [
        (0.0, 3.0, "SPEAKER_01"),
        (3.2, 6.0, "SPEAKER_01"),
        (6.2, 9.0, "SPEAKER_01"),
    ]
    res2 = compute_der(ref, hyp_confused, collar=0.25)
    assert 0.25 < res2["der"] < 0.42
    assert res2["speaker_confusion_rate"] > 0.25
