from functools import partial
import json
import operator

from dtokenizer.interface import BaseTokenizer
from dtokenizer.audio.samples import mono, read_file
from .assets import asset

_BASE = "facebook/hubert-base-ls960"
_PRESETS = {
    "hubert_layer6_code50": (_BASE, "hubert_base_ls960_L6_km50.bin", 6, 50),
    "hubert_layer6_code100": (_BASE, "hubert_base_ls960_L6_km100.bin", 6, 100),
    "hubert_layer6_code200": (_BASE, "hubert_base_ls960_L6_km200.bin", 6, 200),
    "hubert_layer9_code500": (_BASE, "hubert_base_ls960_L9_km500.bin", 9, 500),
    "zh_hubert_layer20_code2000": ("TencentGameMate/chinese-hubert-large", "km_2000.mdl", 20, 2000),
    "mhubert_layer11_code1000": (
        "voidful/mhubert-base", "mhubert_base_vp_en_es_fr_it3_L11_km1000.bin", 11, 1000
    ),
}


VOCODER_FILES = ("hifigan_hubert_layer6_code100_config.json", "hifigan_hubert_layer6_code100_g_00500000")


class _Vocoder:
    """Only fetch HiFi-GAN when decoding is requested."""
    def __init__(self, cache_dir, local_files_only):
        self.file = partial(asset, cache_dir=cache_dir, local_files_only=local_files_only)
        self.model = None

    def __call__(self, code):
        if self.model is None:
            from .modeling_hubert import _Code2Speech
            config = self.file(VOCODER_FILES[0])
            self.model = _Code2Speech(
                tts_checkpoint=self.file(VOCODER_FILES[1]),
                model_cfg=json.loads(config.read_text(encoding="utf-8")),
            )
        # These are per-frame IDs. Duration prediction would expand repeats twice.
        return self.model(code, dur_prediction=False).detach().cpu().numpy().reshape(-1)


def _load(config, sampling_rate=16000, chunk_sec=10, worker=0, return_diff=False, batch=None,
          *, model=None, cache_dir=None, local_files_only=False, device="cpu"):
    try:
        from .modeling_hubert import _Speech2Code
    except ImportError as error:
        raise ImportError("Install the audio extra with pip install '.[audio]'.") from error
    name, filename, layer, size = _PRESETS[config]
    centers = asset(filename, cache_dir, local_files_only)
    sc = _Speech2Code(model or name, centers, layer, sampling_rate=sampling_rate,
                      chunk_sec=chunk_sec, worker=worker, return_diff=return_diff,
                      batch=batch, local_files_only=local_files_only, device=device)
    if sc.C.shape != (sc.model.config.hidden_size, size) or layer > sc.model.config.num_hidden_layers:
        raise ValueError(f"Model dimensions do not match {config}. Use {name}.")
    cs = _Vocoder(cache_dir, local_files_only) if config == "hubert_layer6_code100" else None
    return sc, cs


CONFIG = {name: partial(_load, name) for name in _PRESETS}
hubert_layer6_code50 = CONFIG["hubert_layer6_code50"]
hubert_layer6_code100 = CONFIG["hubert_layer6_code100"]
hubert_layer6_code200 = CONFIG["hubert_layer6_code200"]
hubert_layer9_code500 = CONFIG["hubert_layer9_code500"]
zh_hubert_layer20_code2000 = CONFIG["zh_hubert_layer20_code2000"]


class HubertTokenizer(BaseTokenizer):
    sampling_rate = 16000

    def __init__(self, config, *, model=None, cache_dir=None, local_files_only=False, device="cpu"):
        if config not in CONFIG:
            raise ValueError(f"Unknown HuBERT configuration {config!r}. Choose from {list(CONFIG)}")
        self.config = config
        self.sc, self.cs = CONFIG[config](model=model, cache_dir=cache_dir,
                                          local_files_only=local_files_only, device=device)

    def encode(self, speech, sampling_rate):
        samples = mono(speech, sampling_rate, self.sampling_rate)
        values = self.sc.processor(samples, sampling_rate=self.sampling_rate,
                                   return_tensors="pt").input_values[0]
        result = self.sc(input_values=[values])
        return [int(i) for i in result["code"]], None

    def encode_file(self, input_file):
        return self.encode(*read_file(input_file))

    def decode(self, code):
        if self.cs is None:
            raise ValueError(f"{self.config} is encode-only. Only hubert_layer6_code100 has a vocoder.")
        try:
            ids = [operator.index(value) for value in code]
        except TypeError as error:
            raise ValueError("Expected a sequence of integer code IDs.") from error
        if not ids or min(ids) < 0 or max(ids) >= 100:
            raise ValueError("Use a non-empty sequence of IDs in 0..99.")
        return self.cs(ids)
