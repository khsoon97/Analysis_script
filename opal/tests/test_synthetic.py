"""Synthetic-only regression checks. No study data or original sources are read."""

import importlib
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import SURVIVAL_COLUMNS, survival_summaries
from distribution import METRIC_COLUMNS, summarize_distribution
from hla_cutoff import reflected_kde_cutoff
from spatial import exclusion_counts, summarize_spatial, validate_spatial
from survival import (censor_survival, endpoint_arrays, km_coordinates,
                      multigroup_logrank, time_dependent_roc_cutoff)


class SyntheticChecks(unittest.TestCase):
    def test_endpoint_zero_sentinel_invalid_and_missing_factor(self):
        data = pd.DataFrame({"OS_months": [0, 999, -1, np.inf, np.nan, 12, 24, 15],
                             "OS_event": [1, 0, 1, 1, 0, 1, 2, 0]})
        mask, time, event = endpoint_arrays(data, "OS")
        self.assertEqual(np.flatnonzero(mask).tolist(), [0, 5, 7])
        self.assertEqual(time.tolist(), [0., 12., 15.])
        factor = pd.Series([0, 1, 2, 3, 4, 5, 6, np.nan])
        mask, time, event = endpoint_arrays(data, "OS", factor)
        self.assertEqual(np.flatnonzero(mask).tolist(), [0, 5])
        self.assertEqual(event.tolist(), [1, 1])

    def test_censor_ties_and_horizon_inclusion(self):
        time = np.array([0, 5, 5, 10, 24, 24, 30, 70])
        event = np.array([1, 1, 0, 1, 1, 0, 1, 0])
        self.assertEqual(censor_survival(time, event, 5, False), 1.)
        self.assertAlmostEqual(censor_survival(time, event, 5, True), 6 / 7)
        self.assertAlmostEqual(censor_survival(time, event, 24, False), 6 / 7)
        self.assertAlmostEqual(censor_survival(time, event, 24, True), 9 / 14)

    def test_km_zero_month_and_tied_censor(self):
        result = km_coordinates(np.array([0, 5, 5, 12]), np.array([1, 1, 0, 0]))
        self.assertEqual(result, ([0., 0., 5., 12.], [1., .75, .5, .5], [5., 12.], [.5, .5]))

    def test_roc_low_values_predict_event_and_minimum_groups(self):
        values = np.repeat([10., 20., 30., 40.], 20)
        time = np.repeat([12., 24., 80., 90.], 20)
        event = np.repeat([1, 1, 0, 0], 20)
        r = time_dependent_roc_cutoff(values, time, event, 24.)
        self.assertEqual(r["raw_auc_high_value_predicts_event"], 0.)
        self.assertEqual(r["oriented_auc"], 1.)
        self.assertEqual(r["event_direction"], "Low values predict event")
        self.assertEqual(r["cutoff_percent"], 30.)
        self.assertEqual((r["low_n_endpoint_valid"], r["high_n_endpoint_valid"]), (40, 40))
        self.assertEqual(r["minimum_group_n"], 20)
        self.assertEqual(r["cases_by_horizon"], 40)
        self.assertEqual(len(r["fpr"]), 5)  # All distinct score thresholds retained.
        with self.assertRaisesRegex(ValueError, "minimum-group"):
            time_dependent_roc_cutoff(values[:39], np.tile([12., 80.], 20)[:39],
                                      np.tile([1, 0], 20)[:39], 24.)

    def test_roc_tie_order_and_high_direction(self):
        values = np.repeat(np.arange(5, dtype=float), 20)
        event = np.tile([1, 0], 50)
        time = np.where(event, 12., 80.)
        r = time_dependent_roc_cutoff(values, time, event, 24.)
        self.assertEqual(r["raw_auc_high_value_predicts_event"], .5)
        self.assertEqual(r["event_direction"], "High values predict event")
        self.assertEqual(r["cutoff_percent"], 2.)  # Equal J and balance: first candidate.
        values = np.arange(500, dtype=float)
        event = (values >= 250).astype(int)
        r = time_dependent_roc_cutoff(values, np.where(event, 12., 80.), event, 24.)
        self.assertEqual(r["minimum_group_n"], 50)
        self.assertEqual(r["cutoff_percent"], 250.)

    def test_logrank_ties_and_single_group(self):
        time = np.array([0, 5, 5, 12, 20, 30, 40, 60], dtype=float)
        event = np.array([1, 1, 0, 1, 0, 1, 0, 0])
        score, p, df = multigroup_logrank(time, event, np.tile([0, 1], 4))
        self.assertTrue(np.isfinite(score) and 0 <= p <= 1)
        self.assertEqual(df, 1)
        score, p, df = multigroup_logrank(time, event, np.zeros(8))
        self.assertTrue(np.isnan(score) and np.isnan(p))
        self.assertEqual(df, 0)

    def test_spatial_selection_equal_core_weight_and_tukey_fliers(self):
        data = pd.DataFrame({"group": ["CD4 T"] * 7, "total_cells": [1, 1, 1, 1, 100, 0, 9],
                             "compared_cells": [1, 1, 1, 1, 100, 0, 0],
                             "mean_pos_um": [1, 2, 3, 4, 30, np.nan, 49],
                             "mean_neg_um": [5, 6, 7, 8, 40, np.nan, 49]})
        data = validate_spatial(data)
        pos, neg = summarize_spatial(data)
        self.assertEqual(pos, dict(group="CD4 T", state="pos", n=5, mean=8., median=3.,
                                   q1=2., q3=4., whislo=1., whishi=4., fliers=[30.]))
        self.assertEqual(neg["mean"], 13.2)
        self.assertEqual(exclusion_counts(data)[0], dict(group="CD4 T", included=5,
                         no_target_cells=1, target_present_no_eligible_pair=1, total_selected_cores=7))

    def test_distribution_zero_and_missing_retained_policy(self):
        data = pd.DataFrame({col: [0., 10., 20., np.nan] for col in METRIC_COLUMNS})
        rows = summarize_distribution(data)
        self.assertEqual(len(rows), 13)
        self.assertEqual((rows[0]["n"], rows[0]["median"], rows[0]["q25"], rows[0]["q75"]),
                         (3, 10., 5., 15.))
        self.assertEqual(rows[0]["min"], 0.)

    def test_reflected_kde_symmetric_valley(self):
        values = np.r_[np.linspace(8, 12, 40), np.linspace(88, 92, 40)]
        result = reflected_kde_cutoff(values)
        self.assertAlmostEqual(result["cutoff_percent"], 50., places=4)
        self.assertEqual([r["scott_multiplier"] for r in result["bandwidth_sensitivity"]], [.7, 1, 1.3])
        self.assertTrue(all(r["n_low"] == r["n_high"] == 40 for r in result["bandwidth_sensitivity"]))

    def test_survival_orchestration_hla_threshold_separate_from_roc(self):
        values = np.arange(80, dtype=float)
        event = (values < 40).astype(int)
        data = pd.DataFrame({col: values for col in SURVIVAL_COLUMNS})
        for endpoint in ("OS", "PFS"):
            data[endpoint + "_months"] = np.where(event, 24., 80.)
            data[endpoint + "_event"] = event
        data["HLAIIpos_B_per_B_cell"] = np.tile([20., 80.], 40)
        summaries = survival_summaries(data, 50.123456789)
        self.assertEqual(len(summaries["roc24_cutoffs"]), 14)
        self.assertEqual(len(summaries["logrank_tests"]), 38)
        four = [r for r in summaries["logrank_tests"] if r["comparison"] == "four"]
        self.assertEqual(len(four), 12)
        self.assertTrue(all(r["HLAII_cutoff_percent"] == 50.123456789 for r in four))
        standalone = [r for r in summaries["roc24_cutoffs"] if r["factor"] == "HLAIIpos_B_per_B_cell"]
        self.assertTrue(all(r["cutoff_percent"] == 80. for r in standalone))
        first_risk = summaries["numbers_at_risk"][0]
        self.assertEqual(first_risk["risk_times_months"], "0;30;60")

    def test_import_has_no_analysis_or_output_io(self):
        # Dependencies are already imported; re-executing our modules must not touch inputs/outputs.
        with patch.object(pd, "read_csv", side_effect=AssertionError("read_csv during import")), \
             patch.object(pd.DataFrame, "to_csv", side_effect=AssertionError("to_csv during import")), \
             patch.object(Path, "read_text", side_effect=AssertionError("read_text during import")), \
             patch.object(Path, "write_text", side_effect=AssertionError("write_text during import")), \
             patch.object(Path, "mkdir", side_effect=AssertionError("mkdir during import")):
            for name in ("survival", "distribution", "spatial", "hla_cutoff", "analysis", "cli"):
                importlib.reload(importlib.import_module(name))

    def test_cli_explicit_synthetic_io_and_output_guards(self):
        from cli import main
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            private = base / "private"
            private.mkdir()
            source = private / "synthetic.csv"
            pd.DataFrame({col: [0., 10., 20.] for col in METRIC_COLUMNS}).to_csv(source, index=False)
            output = base / "new-results"
            self.assertEqual(main(["distribution", "--input", str(source), "--output", str(output)]), 0)
            summary = pd.read_csv(output / "violin_summary.csv", float_precision="round_trip")
            self.assertEqual(len(summary), 13)
            self.assertEqual(summary.iloc[0]["median"], 10.)
            for rejected in (output, private / "new-results", Path(__file__).resolve().parents[1] / "outputs"):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    main(["distribution", "--input", str(source), "--output", str(rejected)])
                self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
