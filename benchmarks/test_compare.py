import unittest
from unittest.mock import patch

from benchmarks.compare import muse_summary, swap_used_mib


class SwapUsageTest(unittest.TestCase):
    def test_decimal_separators(self):
        for used in ("4725,75", "4725.75"):
            output = f"total = 5120M  used = {used}M  free = 394M  (encrypted)"
            with self.subTest(used=used), patch("benchmarks.compare.read_sysctl", return_value=output):
                self.assertEqual(swap_used_mib(), 4725.75)

    def test_missing_or_unrecognized_counter(self):
        for output in (None, "total = 5120M", "used = unknown"):
            with self.subTest(output=output), patch("benchmarks.compare.read_sysctl", return_value=output):
                self.assertIsNone(swap_used_mib())


class MuseSummaryTest(unittest.TestCase):
    def test_excludes_warmup_and_keeps_first_text_separate(self):
        rows = [
            dict(phase="warmup", ttft_ms=5000, first_text_ms=6000, elapsed_ms=7000, decode_tok_s=2),
            dict(phase="warm", ttft_ms=100, first_text_ms=600, elapsed_ms=1100, decode_tok_s=10),
            dict(phase="warm", ttft_ms=150, first_text_ms=900, elapsed_ms=1400, decode_tok_s=8),
        ]
        result = muse_summary({"trials": rows})
        self.assertEqual(result["median_ttft_ms"], 125)
        self.assertEqual(result["median_first_text_ms"], 750)
        self.assertEqual(result["median_elapsed_ms"], 1250)
        self.assertEqual(result["median_decode_tok_s"], 9)

    def test_single_hidden_token_has_no_text_or_decode_rate(self):
        row = dict(phase="warm", ttft_ms=100, first_text_ms=None, elapsed_ms=100, decode_tok_s=None)
        result = muse_summary({"trials": [row]})
        self.assertEqual(result["median_ttft_ms"], 100)
        self.assertIsNone(result["median_first_text_ms"])
        self.assertIsNone(result["median_decode_tok_s"])
