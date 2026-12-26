"""Offline regression tests. No downloads, device capture or output in the checkout."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from dtokenizer import EncodecTokenizer, SemanticodecTokenizer
from dtokenizer.__main__ import main

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sample.wav"


class BasicTests(TestCase):
    def test_all_imports_without_installed_models(self):
        result = subprocess.run(
            [sys.executable, "-S", "-c",
             "import dtokenizer as d; from dtokenizer.audio.model import HubertTokenizer;"
             "assert d.audio.HubertTokenizer is HubertTokenizer; print(d.EncodecTokenizer.__name__)"],
            cwd=SAMPLE.parents[1], check=True, capture_output=True, text=True,
        )
        self.assertEqual(result.stdout.strip(), "EncodecTokenizer")

    def test_catalog_and_inspection(self):
        output = StringIO()
        with redirect_stdout(output):
            main(["--list"])
            main(["--inspect", str(SAMPLE)])
        self.assertIn("16000 Hz, 1 channel(s), 52781 samples per channel, 3.30 s", output.getvalue())
        self.assertIn("encodec_24k_6bps  24000 Hz  6 kbps", output.getvalue())

    def test_optional_backend_only_requested_on_use(self):
        with patch.dict(sys.modules, {"semanticodec": None}):
            with self.assertRaisesRegex(ImportError, "SemantiCodec"):
                SemanticodecTokenizer("semanticodec_25_035")
        with self.assertRaisesRegex(ValueError, "Unknown EnCodec"):
            EncodecTokenizer("invalid")

    def test_protect_existing_output(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()):
            prior = Path(tmp, "units.json")
            prior.write_text("preserve")
            with self.assertRaises(SystemExit):
                main(["--encode", str(SAMPLE), "--out-dir", tmp])
            self.assertEqual(prior.read_text(), "preserve")

    def test_reject_ids_in_place_of_decode_state(self):
        codec = object.__new__(EncodecTokenizer)
        if find_spec("torch"):
            with self.assertRaisesRegex(ValueError, "second return value"):
                codec.decode([[3, 4]])

    @skipUnless(find_spec("scipy") and find_spec("numpy"), "install the audio extra")
    def test_resampling_both_layouts_and_invalid_samples(self):
        import numpy as np
        from dtokenizer.audio.samples import mono
        x = np.arange(800, dtype=np.int16)
        y = mono(np.stack([x, x]), 16000, 24000)
        self.assertEqual(len(y), 1200)
        np.testing.assert_array_equal(y, mono(np.stack([x, x], axis=1), 16000, 24000))
        self.assertLess(y.max(), .05)
        for samples, rate in [(x, 0), ([], 16000), ([1.], 16000), ([float("nan")], 16000),
                              (np.ones((3, 800)), 16000)]:
            with self.assertRaises(ValueError):
                mono(samples, rate, 24000)
