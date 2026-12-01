import sys
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from healthcare_pit_gics import event_audit, select_sector, subset_frame
from linguistic_alpha.data.historical_gics import classify_gics
from linguistic_alpha.events.timing import assign_day0


def calls(dates, gvkey="000043", sector="Health Care"):
    return pd.DataFrame({
        "transcriptid": [str(2**53 + i + 1) for i in range(len(dates))],
        "keydevid": [str(i + 20) for i in range(len(dates))],
        "call_date": pd.to_datetime(dates), "call_time_utc": "20:30:00",
        "day0": pd.Timestamp("2024-02-20"), "gvkey": gvkey, "permno": 42,
        "sector": sector, "gind": "351020",
    })


def history(records):
    return pd.DataFrame([
        (key, c, c + "10", c + "1020", c + "102010", start, end)
        for key, c, start, end in records
    ], columns=["gvkey", "gsector", "ggroup", "gind", "gsubind", "indfrom", "indthru"])


class HealthcarePITGICSTests(unittest.TestCase):
    def test_sector_entry_at_effective_boundary_keeps_unseen_test_issuer(self):
        dates = ["2023-08-01", "2024-02-01"]
        events = calls(dates, sector="Financials")
        h = history([("43", "40", "2020-01-01", "2024-01-31"), ("43", "35", "2024-02-01", None)])
        audit = event_audit(events, h, h)
        self.assertEqual(audit.pit_gsector.tolist(), ["40", "35"])
        self.assertEqual(audit.loc[1, "pit_indfrom"], pd.Timestamp("2024-02-01"))
        chosen = select_sector(audit, "pit")
        self.assertFalse(chosen.loc[chosen.year.lt(2024)].gvkey.eq("000043").any())
        self.assertEqual(chosen.transcriptid.tolist(), [str(2**53 + 2)])

    def test_healthcare_exit_includes_last_effective_date(self):
        e = calls(["2024-02-01", "2024-02-02"])
        h = history([("43", "35", "2020-01-01", "2024-02-01"), ("43", "20", "2024-02-02", None)])
        a = event_audit(e, h, h)
        self.assertEqual(a.static_healthcare.tolist(), [True, True])
        self.assertEqual(a.pit_healthcare.tolist(), [True, False])

    def test_unknown_coverage_has_no_current_or_future_fallback(self):
        e = calls(["2024-01-01", "2024-01-02", "2024-01-03"])
        e["gvkey"] = ["43", "44", None]
        h = history([("43", "35", "2024-01-02", None), ("43", "35", None, "2025-01-05")])
        a = event_audit(e, h, h)
        self.assertEqual(a.gics_status.tolist(), ["no_effective_record", "no_historical_record", "missing_gvkey"])
        self.assertTrue(a.gics_source.isna().all())
        self.assertTrue(select_sector(a, "pit").empty)
        self.assertEqual(len(select_sector(a)), len(e))

    def test_overlap_conflicts_stay_unknown_and_agreement_is_resolved_once(self):
        e = calls(["2024-02-01", "2024-02-02"])
        h = history([("43", "35", "2024-01-01", None), ("43", "35", "2024-01-01", None),
                     ("43", "35", "2024-01-30", None), ("43", "20", "2024-02-02", None)])
        a = event_audit(e, h, h)
        self.assertEqual(a.gics_status.tolist(), ["resolved_agreeing_overlap", "ambiguous_history"])
        self.assertEqual(a.gics_matching_spells.tolist(), [2, 3])
        self.assertEqual(a.loc[0, "pit_indfrom"], pd.Timestamp("2024-01-30"))
        self.assertTrue(pd.isna(a.at[1, "pit_gsector"]))
        self.assertEqual(a.transcriptid.tolist(), e.transcriptid.tolist())

    def test_snapshot_disagreement_is_flagged(self):
        e = calls(["2024-02-01"])
        a = event_audit(e, history([("43", "35", "2020-01-01", None)]),
                        history([("43", "40", "2020-01-01", None)]))
        self.assertEqual(a.at[0, "gics_status"], "conflicting_snapshots")
        self.assertFalse(a.at[0, "pit_healthcare"])

    def test_weekend_holiday_and_offset_do_not_move_classification_date(self):
        e = calls(["2024-02-16", "2024-02-19"])
        e["call_time_utc"] = ["21:30:00", "01:00:00"]
        h = history([("43", "40", "2023-01-01", "2024-02-16"), ("43", "35", "2024-02-17", None)])
        a = event_audit(e, h, h)
        self.assertEqual(a.classification_date.tolist(), list(pd.to_datetime(["2024-02-16", "2024-02-18"])))
        self.assertEqual(a.pit_healthcare.tolist(), [False, True])
        market_days = pd.DatetimeIndex(["2024-02-16", "2024-02-20"])
        pd.testing.assert_series_equal(assign_day0(a.clock, market_days).day0, e.day0, check_dtype=False)
        for col in ("day0", "gvkey", "keydevid", "transcriptid", "call_date", "call_time_utc"):
            self.assertEqual(a[col].tolist(), e[col].tolist())
        self.assertEqual(a.permno.tolist(), ["42", "42"])

    def test_no_duplicate_keys_and_no_float_identifier_conversion(self):
        e = calls(["2024-02-01", "2024-02-02"])
        h = history([("43", "35", "2024-01-01", None)])
        e["transcriptid"] += ".0"
        a = event_audit(e, h, h)
        self.assertEqual(a.transcriptid.tolist(), ["9007199254740993", "9007199254740994"])
        e.loc[1, "keydevid"] = e.loc[0, "keydevid"] + ".0"
        with self.assertRaisesRegex(ValueError, "duplicate event key"):
            event_audit(e, h, h)

    def test_nondefault_index_and_reversed_spell(self):
        e = calls(["2024-02-01"]).set_axis([17])
        h = history([("43", "35", "2024-01-01", None)])
        self.assertEqual(classify_gics(e, h, date="call_date").at[17, "pit_gsector"], "35")
        h.loc[0, "indthru"] = "2023-12-31"
        with self.assertRaisesRegex(ValueError, "Inverted validity"):
            classify_gics(e, h, date="call_date")

    def test_default_static_and_common_inputs_are_value_preserving(self):
        e = calls(["2024-02-01", "2024-02-02"])
        h = history([("43", "35", "2024-01-01", "2024-02-01"), ("43", "40", "2024-02-02", None)])
        a = event_audit(e, h, h)
        f = e.assign(car_2_5=[.01, .02], car_2_20=[.03, -.01], tone_answers=[.2, .1], fb_sent_answers=[.4, -.4])
        pd.testing.assert_frame_equal(subset_frame(f, a), f, check_exact=True)
        pd.testing.assert_frame_equal(subset_frame(f, a, "pit"), f.iloc[:1], check_exact=True)


if __name__ == "__main__":
    unittest.main()
