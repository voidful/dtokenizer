"""Verified auxiliary files for the supported HuBERT presets."""
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

_BASE = "https://dl.fbaipublicfiles.com/"
_VOCODER = _BASE + "fairseq/speech_to_speech/vocoder/code_hifigan/hubert_base_100_lj/"
_URLS = {
    **{f"hubert_base_ls960_L6_km{n}.bin": _BASE + f"textless_nlp/gslm/hubert/km{n}/km.bin"
       for n in (50, 100, 200)},
    "hubert_base_ls960_L9_km500.bin": _BASE + "hubert/hubert_base_ls960_L9_km500.bin",
    "km_2000.mdl": "https://huggingface.co/anthony-wss/extract-ssl-bpe/resolve/main/km_2000.mdl",
    "mhubert_base_vp_en_es_fr_it3_L11_km1000.bin": (
        "https://huggingface.co/voidful/mhubert-base/resolve/5467c9bef3fd7af3416b7cebc999f4f7ca966169/"
        "mhubert_base_vp_en_es_fr_it3_L11_km1000.bin"
    ),
    "hifigan_hubert_layer6_code100_config.json": _VOCODER + "config.json",
    "hifigan_hubert_layer6_code100_g_00500000": _VOCODER + "g_00500000",
}
_SHA256 = {
    "hubert_base_ls960_L6_km50.bin": "d01a7d5bc2c54b7b5f25f321ba525b4d230b06e3927f90bad0394198bc89f494",
    "hubert_base_ls960_L6_km100.bin": "f14a3104615485381fc489701d6761c9abbdbb0d43607cf55518a1e2891023fe",
    "hubert_base_ls960_L6_km200.bin": "b3c46c9cdd1707ad852dd53c359aa73942e79d53c432a9a8a419ed046408024b",
    "hubert_base_ls960_L9_km500.bin": "4450dcbc90aa7d0553306a4b0fafef35c9b3c840468f02969273dfbb9db89a23",
    "hifigan_hubert_layer6_code100_config.json": "769cd70effba4278d2d7eef7d5c42177651b9273f0678b418e7d48e2665f6043",
    "hifigan_hubert_layer6_code100_g_00500000": "b46cc9778377a3c1b72b44ff815126469511676083d728f1c0677a1be0f6bc36",
    "km_2000.mdl": "0cd2312c261968bfbff04486e1e07ea898326dfdefb79727b517c746a1688d91",
    "mhubert_base_vp_en_es_fr_it3_L11_km1000.bin": "c70f5416c38044d0c20e33fdeedf4533974a8ac4029985cdef3b755038381a0b"
}


def verify(path, name):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != _SHA256[name]:
        raise ValueError(f"Checksum mismatch for {path}. Use a clean cache or replace it from {_URLS[name]}.")
    return path


def asset(name, cache_dir=None, local_files_only=False):
    cache = Path(cache_dir or os.getenv("DTOKENIZER_CACHE", "~/.cache/dtokenizer")).expanduser()
    path = cache / name
    if path.is_file():
        return verify(path, name)
    if local_files_only:
        raise FileNotFoundError(f"Missing {path}. Download {_URLS[name]} there before going offline.")
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        part = Path(tmp) / name
        with urlopen(_URLS[name], timeout=60) as source, part.open("wb") as stream:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                stream.write(block)
        verify(part, name)
        part.replace(path)
    return path
