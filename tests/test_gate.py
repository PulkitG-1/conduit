"""The gate's maths, on synthetic signals. No audio, no models."""

from __future__ import annotations

import itertools
import json
import math
import random
from typing import ClassVar

import calibrate as C
import numpy as np
import pytest

from conduit import config, gate
from conduit.gate import Gate


def sig(text: str = "open spotify", dur: float = 1.2, rms_db: float = -25.0,
        lp: float = -0.3, nsp: float = 0.02, comp: float = 1.4) -> gate.Signals:
    return {"text": text, "duration": dur, "rms_db": rms_db, "avg_logprob": lp,
            "no_speech_prob": nsp, "compression_ratio": comp,
            "chars_per_sec": len(text) / max(dur, 0.1)}


class TestSignals:
    RESULT: ClassVar = {"text": " Open notes. ",
              "segments": [{"start": 0.0, "end": 1.0, "avg_logprob": -0.4,
                            "no_speech_prob": 0.01, "compression_ratio": 1.2},
                           {"start": 1.0, "end": 3.0, "avg_logprob": -0.1,
                            "no_speech_prob": 0.30, "compression_ratio": 1.9}]}

    @pytest.fixture
    def s(self) -> gate.Signals:
        return gate.signals(self.RESULT, np.full(16000 * 3, 0.1, dtype="float32"), 16000)

    def test_text_is_stripped(self, s) -> None:
        assert s["text"] == "Open notes."

    def test_duration_comes_from_the_audio(self, s) -> None:
        assert s["duration"] == pytest.approx(3.0)

    def test_avg_logprob_is_duration_weighted_not_a_plain_mean(self, s) -> None:
        assert s["avg_logprob"] == pytest.approx(-0.2)  # a plain mean would be -0.25

    def test_worst_segment_wins(self, s) -> None:
        assert s["no_speech_prob"] == 0.30
        assert s["compression_ratio"] == 1.9

    def test_loudness_and_rate(self, s) -> None:
        assert s["rms_db"] == pytest.approx(20 * math.log10(0.1), abs=0.01)
        assert s["chars_per_sec"] == pytest.approx(11 / 3)

    def test_no_segments_falls_back_to_worst_case(self) -> None:
        s0 = gate.signals({"text": "hi", "segments": []}, None, 16000)
        assert s0["avg_logprob"] == -3.0 and s0["no_speech_prob"] == 1.0


@pytest.mark.parametrize(("s", "why"), [
    (sig(text=""), "empty"),
    (sig(text="a"), "empty"),
    (sig(text="Thank you."), "known hallucination"),
    (sig(text="google play " * 6, dur=12.0), "repetition loop"),
])
def test_reject_rules(s: gate.Signals, why: str) -> None:
    assert gate.reject(s) == why


def test_reject_impossible_speech_rate() -> None:
    assert gate.reject(sig(text="x" * 200, dur=1.0)) is not None


@pytest.mark.parametrize("s", [sig(text="open spotify"), sig(text="pause", dur=0.4)])
def test_real_commands_pass_the_rules(s: gate.Signals) -> None:
    assert gate.reject(s) is None  # "pause" in 0.4 s is 12.5 chars/s, under the limit


class TestAuc:
    def test_nan_when_one_class_is_absent(self) -> None:
        assert math.isnan(C.auc([0.9, 0.8], [1, 1]))

    @pytest.mark.parametrize(("scores", "labels", "want"), [
        ([0.9, 0.1], [1, 0], 1.0), ([0.1, 0.9], [1, 0], 0.0), ([0.5, 0.5], [1, 0], 0.5)])
    def test_values(self, scores, labels, want) -> None:
        assert C.auc(scores, labels) == want


@pytest.fixture(scope="module")
def fitted():
    rng = random.Random(0)
    X, Y = [], []
    for _ in range(60):
        good = rng.random() < 0.6
        X.append([rng.gauss(-0.3 if good else -1.1, 0.2), rng.gauss(0.02 if good else 0.4, 0.05)])
        Y.append(1 if good else 0)
    w, b, mean, std = C.fit(X, Y)
    preds = [C.predict(x, w, b, mean, std) for x in X]
    return X, Y, (w, b, mean, std), preds


class TestFit:
    def test_separable_data_gives_high_auc(self, fitted) -> None:
        _, Y, _, preds = fitted
        assert C.auc(preds, Y) > 0.9

    def test_every_prediction_is_a_probability(self, fitted) -> None:
        assert all(0.0 <= p <= 1.0 for p in fitted[3])

    def test_beats_the_base_rate(self, fitted) -> None:
        _, Y, _, preds = fitted
        assert C.brier(preds, Y) < C.brier([sum(Y) / len(Y)] * len(Y), Y)

    def test_a_zero_variance_column_does_not_divide_by_zero(self) -> None:
        Xc = [[1.0, 2.0]] * 10
        w, b, m, s = C.fit(Xc, [1, 0] * 5)
        assert all(x == 1.0 for x in s)
        assert not math.isnan(C.predict(Xc[0], w, b, m, s))

    def test_the_shipped_path_and_the_fitting_path_cannot_drift(self, fitted) -> None:
        X, _, (w, b, mean, std), preds = fitted
        g = Gate({"features": ["avg_logprob", "no_speech_prob"],
                  "mean": [float(m) for m in mean], "std": [float(s) for s in std],
                  "w": [float(x) for x in w], "b": float(b), "threshold": 0.5})
        assert g.confidence({"avg_logprob": X[0][0], "no_speech_prob": X[0][1]}) == \
            pytest.approx(preds[0], abs=1e-9)


class TestVerdict:
    def test_rules_win_before_the_model_runs(self) -> None:
        g = Gate({"features": [], "mean": [], "std": [], "w": [], "b": 5.0, "threshold": 0.5})
        assert g.verdict(sig(text=""))[0] == "reject"

    def test_no_gate_is_a_no_op(self) -> None:
        v, p, _ = Gate().verdict(sig())
        assert (v, p) == ("act", 1.0)
        assert Gate().calibrated is False

    def test_below_the_bar_asks_again(self) -> None:
        g = Gate({"features": [], "mean": [], "std": [], "w": [], "b": -5.0,
                  "threshold": 0.75, "thresholds": {"safe": 0.65, "destructive": 0.75}})
        v, p, why = g.verdict(sig(), "safe")
        assert v == "clarify" and p < 0.65 and "below 0.65" in why

    def test_an_unknown_risk_gets_the_strict_bar(self) -> None:
        g = Gate({"features": [], "mean": [], "std": [], "w": [], "b": 0.0,
                  "threshold": 0.75, "thresholds": {"safe": 0.65, "destructive": 0.75}})
        assert g.threshold() == 0.75 and g.threshold("something new") == 0.75


class TestLoading:
    def test_the_shipped_gate_loads_under_the_shipped_prompt(self) -> None:
        g = Gate.load(asr_prompt=config.ASR_PROMPT)
        assert g.calibrated, g.why_off
        assert g.params is not None and list(g.params["features"]) == list(gate.ACTIVE)

    def test_a_gate_fitted_under_another_prompt_is_refused(self, tmp_path) -> None:
        params = json.loads(config.GATE_FILE.read_text())
        (tmp_path / "gate.json").write_text(json.dumps(params | {"asr_prompt": "other"}))
        g = Gate.load(tmp_path / "gate.json", asr_prompt=config.ASR_PROMPT)
        assert not g.calibrated and "different ASR prompt" in g.why_off

    def test_missing_and_broken_files_turn_the_gate_off(self, tmp_path) -> None:
        assert not Gate.load(tmp_path / "nope.json").calibrated
        (tmp_path / "bad.json").write_text("{")
        assert "unreadable" in Gate.load(tmp_path / "bad.json").why_off


class TestRates:
    SC: ClassVar = [0.9, 0.8, 0.6, 0.4, 0.2, 0.1]
    LB: ClassVar = [1, 1, 1, 0, 0, 0]

    def test_a_clean_split_has_no_errors(self) -> None:
        fa, fr, _, _ = C.rates(self.SC, self.LB, 0.5)
        assert fa == 0.0 and fr == 0.0

    def test_lowering_the_threshold_admits_a_negative(self) -> None:
        assert C.rates(self.SC, self.LB, 0.3)[0] == pytest.approx(1 / 3)

    def test_raising_it_rejects_a_positive(self) -> None:
        assert C.rates(self.SC, self.LB, 0.7)[1] == pytest.approx(1 / 3)

    def test_false_accept_never_rises_with_the_threshold(self) -> None:
        fas = [C.rates(self.SC, self.LB, t / 20)[0] for t in range(1, 20)]
        assert all(b <= a for a, b in itertools.pairwise(fas))


def test_reliability_bins() -> None:
    rows = C.reliability([0.05, 0.15, 0.85, 0.95, 1.0], [0, 0, 1, 1, 1])
    assert sum(r[2] for r in rows) == 5  # every clip in exactly one bin, 1.0 included
    assert rows[0][4] == 0.0 and rows[-1][4] == 1.0


def test_calibration_refuses_thin_data() -> None:
    assert C.MIN_NEGATIVES >= 8
    assert C.MAX_FALSE_ACCEPT <= 0.10
