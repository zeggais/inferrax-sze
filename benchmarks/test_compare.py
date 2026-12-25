import unittest
from unittest.mock import patch

from benchmarks.compare import main, muse_summary, swap_used_mib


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
        self.assertNotIn("median_draft_calls", result)

    def test_draft_stats_exclude_warmup_and_keep_undefined_rates(self):
        trial = dict(phase="warm", ttft_ms=100, first_text_ms=None, elapsed_ms=600, decode_tok_s=8,
                     draft_calls=2, draft_total_ms=44, avg_draft_ms=22, decode_rounds=3, ingest_tokens=173,
                     drafted_tokens=5, verified=3, accepted=1, accept_rate=1 / 3, replayed=0)
        rows = [dict(trial, phase="warmup", draft_calls=20, accept_rate=1), trial]
        result = muse_summary({"draft_format": "int4-g64", "trials": rows})
        self.assertEqual(result["median_draft_calls"], 2)
        self.assertEqual(result["median_accept_rate"], 0.3333)
        empty = dict(trial, draft_calls=0, verified=0, accepted=0, accept_rate=None, avg_draft_ms=None)
        result = muse_summary({"draft_format": "int4-g64", "trials": [empty]})
        self.assertIsNone(result["median_accept_rate"])
        self.assertIsNone(result["median_avg_draft_ms"])


class MuseCommandTest(unittest.TestCase):
    def test_forwards_draft_options_after_the_positional_arguments(self):
        base = ["bench", "target", "3", "128", "one prompt"]
        argv = ["compare.py", "muse", "--muse-bin", "bench", "--model", "target", "--prompt", "one prompt"]
        for options, suffix in [
            ([], []),
            (["--draft", "d"], ["--draft", "d", "--draft-format", "int4"]),
            (["--draft", "d", "--lookahead", "3", "--draft-format", "bf16"],
             ["--draft", "d", "--draft-format", "bf16", "--lookahead", "3"]),
        ]:
            with self.subTest(options=options), patch("sys.argv", argv + options), \
                    patch("benchmarks.compare.read_sysctl", return_value=None), \
                    patch("benchmarks.compare.Path.is_file", return_value=True), \
                    patch("benchmarks.compare.subprocess.run") as run:
                # Preserve a nonzero exit, including failure to match greedy IDs.
                run.return_value.returncode = 1
                self.assertEqual(main(), 1)
                self.assertEqual(run.call_args.args[0], base + suffix)

    def test_rejects_missing_draft_or_invalid_lookahead(self):
        for options in (["--lookahead", "5"], ["--draft-format", "int4"],
                        ["--draft", "d", "--lookahead", "0"], ["--draft", "d", "--lookahead", "8"]):
            with self.subTest(options=options), patch("sys.argv", ["compare.py", "muse", *options]), \
                    patch("benchmarks.compare.read_sysctl", return_value=None), \
                    patch("benchmarks.compare.Path.is_file", return_value=True), \
                    patch("sys.stderr"), patch("benchmarks.compare.subprocess.run") as run:
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)
                run.assert_not_called()
