import hashlib
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stderr
from unittest import TestCase
from unittest.mock import patch

from dtokenizer import HubertTokenizer
from dtokenizer.__main__ import main
from dtokenizer.audio.model.hubert_model import assets

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sample.wav"


class HubertTests(TestCase):
    def test_unknown_config_fails_before_load(self):
        with self.assertRaisesRegex(ValueError, "hubert_layer6_code100"):
            HubertTokenizer("invalid")

    def test_encode_only_and_bad_ids(self):
        model = object.__new__(HubertTokenizer)
        model.config = "hubert_layer9_code500"
        model.cs = None
        with self.assertRaisesRegex(ValueError, "encode-only"):
            model.decode([0])
        model.cs = lambda ids: ids
        for ids in ([], [-1], [100], [1.5]):
            with self.assertRaises(ValueError):
                model.decode(ids)
        self.assertEqual(model.decode([0, 99]), [0, 99])

    def test_cli_rejects_missing_vocoder_before_downloading(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()) as err:
            out = Path(tmp, "new")
            with self.assertRaises(SystemExit):
                main(["--encode", str(SAMPLE), "--config", "hubert_layer9_code500",
                      "--out-dir", str(out), "--decode"])
            self.assertIn("encode-only", err.getvalue())
            self.assertFalse(out.exists())

    def test_verified_cache_hit_and_corruption(self):
        with TemporaryDirectory() as tmp:
            name = "hubert_base_ls960_L6_km100.bin"
            content = b"mock centers"
            digest = hashlib.sha256(content).hexdigest()
            with patch.dict(assets._SHA256, {name: digest}), patch.object(assets, "urlopen") as get:
                with self.assertRaises(FileNotFoundError):
                    assets.asset(name, tmp, local_files_only=True)
                get.assert_not_called()
                get.return_value = BytesIO(content)
                path = assets.asset(name, tmp)
                self.assertEqual(path.read_bytes(), content)
                self.assertEqual(assets.asset(name, tmp, local_files_only=True), path)
                path.write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "Checksum"):
                    assets.asset(name, tmp)
                get.assert_called_once()

    def test_interrupted_download_never_exposes_bad_cache_entry(self):
        with TemporaryDirectory() as tmp, patch.object(assets, "urlopen", return_value=BytesIO(b"partial")):
            with self.assertRaisesRegex(ValueError, "Checksum"):
                assets.asset("hubert_base_ls960_L6_km50.bin", tmp)
            self.assertFalse(list(Path(tmp).iterdir()))
