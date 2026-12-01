import math
import unittest
from pathlib import Path

import pandas as pd

from linguistic_alpha.features.healthcare_lm import (
    apply_corrected_lm9, lm_features, load_answer_vocabularies, prior_four_change, score_answers,
)


ROOT = Path(__file__).resolve().parents[1]


class HealthcareLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.uncertainty, cls.weak = load_answer_vocabularies(ROOT / "data/MasterDictionary.csv")

    def test_project_dictionary_overlap(self):
        self.assertEqual((len(self.uncertainty), len(self.weak), len(self.weak & self.uncertainty)),
                         (297, 27, 27))
        self.assertIn("MIGHT", self.weak)
        self.assertIn("RISK", self.uncertainty - self.weak)

    def test_answer_extraction_tokenization_and_per_thousand(self):
        components = pd.DataFrame({
            "transcriptcomponenttypeid": [1, 2, 3, 4, 4, 7],
            "componenttext": ["might", "might", "risk", "MiGhT-might risk #123 sales", "ship", "risk"],
            "role": ["Operator", "Executive", "Analyst", "Executive", None, "Other"],
        })
        score = score_answers(components, self.uncertainty, self.weak)
        self.assertEqual(score["words_answers"], 5)
        self.assertEqual(score["weak_modal_count"], 2)
        self.assertEqual(score["uncertainty_count"], 3)
        self.assertEqual(score["hedging_answers"], 400)
        self.assertEqual(score["uncertainty_answers"], 600)

    def test_empty_answers_and_observed_zero_hedging(self):
        components = pd.DataFrame({"transcriptcomponenttypeid": [3, 4, 4],
                                   "componenttext": ["might", None, "?! 12"]})
        score = score_answers(components, self.uncertainty, self.weak)
        self.assertEqual(score["words_answers"], 0)
        self.assertTrue(math.isnan(score["hedging_answers"]))
        self.assertTrue(math.isnan(score["uncertainty_answers"]))
        components.loc[1, "componenttext"] = "risk"
        score = score_answers(components, self.uncertainty, self.weak)
        self.assertEqual(score["hedging_answers"], 0)
        self.assertEqual(score["uncertainty_answers"], 1000)

    def test_change_uses_prior_four_positions_within_permno(self):
        events = pd.DataFrame({"permno": [1, 1, 2, 1, 1, 1, 1, 1], "call_date": [
            "2024-06-01", "2024-01-01", "2024-03-01", "2024-02-01", "2024-03-01",
            "2024-04-01", "2024-05-01", "2024-07-01",
        ]})
        levels = pd.Series([50, 100, 200, 20, None, 40, None, 60])
        observed = prior_four_change(events, levels)
        expected = pd.Series([20, None, None, -80, None, -20, None, 15])
        pd.testing.assert_series_equal(observed, expected, check_names=False, atol=1e-12, rtol=0)

    def test_change_requires_an_observed_value_in_lookback(self):
        events = pd.DataFrame({"permno": 1, "call_date": pd.date_range("2024-01-01", periods=7)})
        levels = pd.Series([20, None, None, None, None, 50, 30])
        expected = pd.Series([None, None, None, None, None, None, -20.0])
        pd.testing.assert_series_equal(prior_four_change(events, levels), expected, check_names=False)

    def test_versions_and_exact_preservation_when_attaching(self):
        legacy = lm_features("legacy_lm8")
        corrected = lm_features("corrected_lm9")
        self.assertEqual(len(legacy), 8)
        self.assertEqual(len(set(corrected)), 9)
        self.assertEqual(tuple(c for c in corrected if c != "hedging_answers"), legacy)
        with self.assertRaises(KeyError):
            lm_features("lm")

        frame = pd.DataFrame({name: [1.5, None] for name in corrected}, index=[9, 4])
        frame = frame.assign(keydevid=["200", "100"], transcriptid=["9007199254740994", "9007199254740993"],
                             companyid="20", gvkey="000022", permno="11", call_date=pd.Timestamp("2024-01-01"),
                             sue=[2.3, 5.0], fb_sent_answers=[0.2, 0.1])
        correction = frame.iloc[::-1].copy()
        correction["transcriptid"] += ".0"
        correction["hedging_answers"] = [None, 0.5]
        correction["hedging_answers_chg"] = [None, 0.2]
        result = apply_corrected_lm9(frame, correction)
        self.assertEqual(result.index.tolist(), [9, 4])
        self.assertEqual(result.loc[9, "hedging_answers"], 0.5)
        self.assertEqual(result.loc[9, "hedging_answers_chg"], 0.2)
        unaffected = frame.columns.difference(["hedging_answers", "hedging_answers_chg"])
        pd.testing.assert_frame_equal(result[unaffected], frame[unaffected], check_exact=True)
        correction.loc[4, "tone_gap"] = 0.0
        with self.assertRaises(AssertionError):
            apply_corrected_lm9(frame, correction)
        correction.loc[4, "keydevid"] = "500"
        with self.assertRaises(ValueError):
            apply_corrected_lm9(frame, correction)


if __name__ == "__main__":
    unittest.main()
