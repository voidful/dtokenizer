from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from dtokenizer.__main__ import main


class CacheTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.model = Path(folder.name)
        self.config = self.model / "config.json"
        self.config.write_text('{"model_type":"encodec"}')

    def check(self, *args, status=0, preset="encodec_24k_6bps"):
        output = StringIO()
        with redirect_stdout(output), patch("urllib.request.urlopen", side_effect=AssertionError):
            try:
                main(["--check-cache", "--config", preset, "--model", str(self.model),
                      "--assets", str(self.model / "empty"), *args])
            except SystemExit as error:
                self.assertEqual(error.code, status)
            else:
                self.assertEqual(status, 0)
        return output.getvalue()

    def test_weights_missing_empty_pointer_and_present(self):
        self.assertIn("missing model.safetensors", self.check(status=1))
        file = self.model / "model.safetensors"
        file.touch()
        self.assertIn("empty", self.check(status=1))
        file.write_text("version https://git-lfs.github.com/spec/v1")
        self.assertIn("LFS pointer", self.check(status=1))
        file.write_bytes(b"presence only")
        self.assertIn("files found", self.check("--decode"))

    def test_index_requires_every_shard(self):
        index = self.model / "pytorch_model.bin.index.json"
        index.write_text(json.dumps({"weight_map": {"layer": "../sibling.bin"}}))
        self.assertIn("invalid shard", self.check(status=1))
        index.write_text(json.dumps({"weight_map": {"a": "1.bin", "b": "2.bin"}}))
        (self.model / "1.bin").write_bytes(b"one")
        self.assertIn("2.bin", self.check(status=1))
        (self.model / "2.bin").write_bytes(b"two")
        self.assertIn("files found", self.check())

    def test_invalid_config(self):
        self.config.write_text("{")
        self.assertIn("invalid config.json", self.check(status=1))
        self.config.write_text('{"model_type":"encodec","sampling_rate":48000}')
        self.assertIn("24 kHz", self.check(status=1))

    def test_hubert_only_checks_vocoder_for_decoding(self):
        self.config.write_text('{"model_type":"hubert"}')
        options = dict(status=1, preset="hubert_layer6_code100")
        self.assertIn("preprocessor_config.json", self.check(**options))
        self.assertIn("km100.bin", self.check(**options))
        self.assertNotIn("hifigan", self.check(**options))
        self.assertIn("hifigan", self.check("--decode", **options))
        self.assertFalse((self.model / "empty").exists())
        self.assertIn("encode only", self.check("--decode", status=1, preset="hubert_layer9_code500"))
