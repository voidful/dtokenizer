from contextlib import nullcontext
import sys

from dtokenizer.interface import BaseTokenizer
from dtokenizer.audio.samples import mono, read_file

DEFAULT_MODEL = "facebook/encodec_24khz"
CONFIG = {
    "encodec_24k_1_5bps": 1.5,
    "encodec_24k_3bps": 3.0,
    "encodec_24k_6bps": 6.0,
    "encodec_24k_12bps": 12.0,
    "encodec_24k_24bps": 24.0,
}


class EncodecTokenizer(BaseTokenizer):
    sampling_rate = 24000

    def __init__(self, config, *, model=DEFAULT_MODEL,
                 local_files_only=False, device="cpu"):
        if config not in CONFIG:
            raise ValueError(f"Unknown EnCodec configuration {config!r}. Choose from {list(CONFIG)}")
        try:
            from transformers import EncodecModel
        except ImportError as error:
            raise ImportError("Install audio dependencies with pip install '.[audio]'.") from error
        self.bandwidth = CONFIG[config]
        self.model = EncodecModel.from_pretrained(model, local_files_only=local_files_only)
        if (self.model.config.sampling_rate != self.sampling_rate or
                self.model.config.audio_channels != 1 or self.model.config.chunk_length is not None):
            raise ValueError("Use an unchunked 24 kHz mono EnCodec checkpoint.")
        self.model.to(device).eval()

    def _backend(self):
        import torch

        # On macOS CPU, oneDNN may fail to create EnCodec's LSTM primitive.
        # Use native kernels for this operation, then restore the prior setting.
        if sys.platform == "darwin" and self.model.device.type == "cpu" and torch.backends.mkldnn.is_available():
            return torch.backends.mkldnn.flags(enabled=False)
        return nullcontext()

    def encode(self, input_array, sampling_rate):
        import torch

        samples = mono(input_array, sampling_rate, self.sampling_rate)
        inputs = torch.from_numpy(samples)[None, None].to(self.model.device)
        with torch.inference_mode(), self._backend():
            result = self.model.encode(inputs, bandwidth=self.bandwidth, return_dict=True)
        # Keep the (frames, valid_length) payload separate from the [codebooks, time] IDs.
        frames = list(zip(result.audio_codes, result.audio_scales))
        return result.audio_codes[0, 0].cpu(), (frames, len(samples))

    def encode_file(self, input_file):
        return self.encode(*read_file(input_file))

    def decode(self, stuff_for_decode):
        import torch

        if not isinstance(stuff_for_decode, tuple) or len(stuff_for_decode) != 2:
            raise ValueError("Pass the second return value from encode or encode_file.")
        frames, length = stuff_for_decode
        if len(frames) != 1 or length <= 0:
            raise ValueError("Expected one non-empty 24 kHz frame.")
        codes, scale = frames[0]
        if scale is not None:
            scale = scale.to(self.model.device)
        with torch.inference_mode(), self._backend():
            result = self.model.decode(codes[None].to(self.model.device), [scale], return_dict=True)
        return result.audio_values[0, 0, :length].cpu().numpy()
