import math

from dtokenizer.interface import BaseTokenizer
from dtokenizer.audio.samples import mono

CONFIG = {
    "semanticodec_25_035": (25, 32768),
    "semanticodec_25_034": (25, 16384),
    "semanticodec_25_033": (25, 8192),
    "semanticodec_25_031": (25, 4096),
}


class SemanticodecTokenizer(BaseTokenizer):
    sampling_rate = 16000

    def __init__(self, config):
        if config not in CONFIG:
            raise ValueError(f"Unknown SemantiCodec configuration {config!r}. Choose from {list(CONFIG)}")
        try:
            from semanticodec import SemantiCodec
        except ImportError as error:
            raise ImportError(
                "This optional tokenizer requires https://github.com/haoheliu/SemantiCodec-inference"
            ) from error
        self.model = SemantiCodec(*CONFIG[config])

    def encode(self, speech, sampling_rate):
        import torch
        from semanticodec.main import AUDIOMAE_PATCH_DURATION, SEGMENT_DURATION, MEL_TARGET_LENGTH
        from semanticodec.utils import extract_kaldi_fbank_feature

        waveform = torch.from_numpy(mono(speech, sampling_rate, self.sampling_rate))[None]
        duration = waveform.shape[1] / self.sampling_rate
        duration = math.ceil(duration / AUDIOMAE_PATCH_DURATION) * AUDIOMAE_PATCH_DURATION
        target_len = math.ceil(8 * duration / AUDIOMAE_PATCH_DURATION / self.model.stack_factor_K)
        segment = int(self.sampling_rate * SEGMENT_DURATION)
        waveform = torch.nn.functional.pad(waveform, (0, -waveform.shape[1] % segment))
        frames = MEL_TARGET_LENGTH * (waveform.shape[1] // segment)
        mel = extract_kaldi_fbank_feature(waveform, self.sampling_rate, target_length=frames)
        with torch.inference_mode():
            tokens = self.model.encoder(mel["ta_kaldi_fbank"].unsqueeze(0).to(self.model.device))
        return tokens[:, :target_len, :], None

    def encode_file(self, input_file):
        return self.model.encode(input_file), None

    def decode(self, code):
        return self.model.decode(code)
