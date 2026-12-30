# dtokenizer

Turn one recording into discrete units. Use **HuBERT** for a sequence of
speech cluster IDs, or **EnCodec** for several codebooks and a reconstruction.
Try the [included synthetic speech clip](examples/sample.wav) first.

[Examples](examples) · [Python package](pyproject.toml) · [Dependencies](requirements.txt) · [Tests](test)

## Start without weights

From a checkout, Python 3.10+ alone can list presets and inspect the sample.

```sh
python -m dtokenizer --list
python -m dtokenizer --inspect examples/sample.wav
```

```text
sample.wav: 16000 Hz, 1 channel(s), 52781 samples per channel, 3.30 s
```

`--list` shows supported configurations. `--inspect` reads the WAV header.
To check what is already on this computer before encoding, run:

```sh
python -m dtokenizer --check-cache
python -m dtokenizer --check-cache --config encodec_24k_6bps --decode
```

The first command lists all presets, including missing files. The second checks
one preset and exits with code 1 if it is unavailable. Neither downloads weights.
Without `huggingface_hub`, point `--model` at a local checkpoint directory for
the single-preset check. A successful check covers file presence and basic checks only.
See [local and cached runs](#local-and-cached-runs) for HuBERT and vocoder files.
Add `--offline` when encoding to prevent downloads.

Encoding needs the audio dependencies and the chosen model. Use a fresh
virtual environment (Python 3.12 works).

```sh
python -m pip install '.[audio]'
python -m dtokenizer --encode examples/sample.wav --config encodec_24k_6bps --out-dir demo-encodec --decode
python -m dtokenizer --encode examples/sample.wav --config hubert_layer6_code100 --out-dir demo-hubert --decode
```

The first run downloads weights. Both examples use CPU by default. Each writes
`units.json` (configuration, model sample rate, shape, integer IDs) and, with
`--decode`, `decoded.wav`. Use a **new** directory for every run. Removing
`--decode` skips synthesis and avoids the HuBERT vocoder download.

| Preset | Sample output | Decoded WAV |
| --- | --- | --- |
| `encodec_24k_6bps` | 8 codebooks × 248 frames, IDs 0–1023 | 79,172 samples at 24,000 Hz |
| `hubert_layer6_code100` | 164 speech units, IDs 0–99 | 52,480 samples at 16,000 Hz |
| `mhubert_layer11_code1000` | 164 speech units, IDs 0–999 | Encode only |

The shape depends on clip length and preset. HuBERT maps to a speech
representation. Its optional vocoder synthesizes one frame per ID and will
change the sound. EnCodec uses lossy compression. For the sample sentence
“Welcome to the speech recognition demo.” we used eSpeak US English at speed
148 and resampled to 16 kHz with a short leading and trailing pause.

## Python API

```python
from dtokenizer import EncodecTokenizer, HubertTokenizer
import soundfile as sf

audio = "examples/sample.wav"
codec = EncodecTokenizer("encodec_24k_6bps")
codes, state = codec.encode_file(audio)
print(tuple(codes.shape))  # (8, 248)
reconstructed = codec.decode(state)
sf.write("my-encodec.wav", reconstructed, codec.sampling_rate)

speech = HubertTokenizer("hubert_layer6_code100")
ids, _ = speech.encode_file(audio)
print(len(ids))  # 164
synthesized = speech.decode(ids)
sf.write("my-hubert.wav", synthesized, speech.sampling_rate)
```

Choose fresh filenames when calling `sf.write`. It replaces existing files.
`encode(samples, sampling_rate)` uses the same processing as `encode_file(path)`.
Supply one mono or stereo waveform as a NumPy array or PyTorch tensor. Stereo
channels are averaged. Float samples and signed PCM are accepted. Always
supply the **input** rate in Hz and write output at `tokenizer.sampling_rate`.

- EnCodec returns a tensor of shape `[codebooks, frames]`. Keep the **second**
  return value for decoding. It includes frame data and the valid sample count.
  The JSON IDs alone do not include that state. Configuration names retain their
  historical `bps` suffix, with bandwidths 1.5, 3, 6, 12 and 24 **kbps**.
- HuBERT returns a flat list of Python integers and `None`. Only
  `hubert_layer6_code100` has a matching vocoder. Other configurations are
  encode-only. A preset must be used with its matching layer, model and centers.
- SemantiCodec remains an optional Python backend. To construct
  `SemanticodecTokenizer` follow the [upstream installation instructions](https://github.com/haoheliu/SemantiCodec-inference).
  Its dependencies are independent of the other two backends.

## Local and cached runs

Use `--list` to see supported presets. Before disconnecting, run the following
checks to see which files are already on disk. No model is loaded or downloaded.

```sh
python -m dtokenizer --check-cache
python -m dtokenizer --check-cache --config hubert_layer6_code100 --decode
python -m dtokenizer --check-cache --config encodec_24k_6bps --model /path/to/local-checkpoint
```

With `--config` the command exits 1 for missing or invalid inputs. Without it
you get an inventory of all CLI presets. Add `--decode` to include the vocoder
when needed. Hub IDs use the [Hugging Face cache](https://huggingface.co/docs/huggingface_hub/en/package_reference/cache)
via `huggingface_hub` (installed by the audio extra). A local directory works
with standard Python. `files found` checks metadata, weight file presence and
HuBERT asset checksums. It does not validate model tensors or installed
dependencies. Use a short `--offline` encode for an end-to-end check.

After running a preset online, add `--offline` to reuse its cached weights. Alternatively use
`--model /path/to/local-checkpoint` for a matching Transformers directory.
For example, a local [EnCodec 24 kHz](https://huggingface.co/facebook/encodec_24khz)
directory needs its configuration and weights.

HuBERT needs a feature extractor, model and clustering file. Point
`--assets` or `DTOKENIZER_CACHE` at a directory of auxiliary files. The default
is `~/.cache/dtokenizer`. See [the list of URLs, names and checksums](dtokenizer/audio/model/hubert_model/assets.py).
A missing file in offline mode gives its expected name and URL. For synthesis
also cache the two HiFi-GAN files. Existing files with different checksums
are rejected. The original clustering files may trigger scikit-learn
version warnings. The code reads their centers for nearest-neighbor lookup.

```python
from dtokenizer import HubertTokenizer

speech = HubertTokenizer(
    "hubert_layer6_code100",
    model="/path/to/hubert-base-ls960",
    cache_dir="/path/to/auxiliary-files",
    local_files_only=True,
)
```

Model families are [HuBERT base](https://huggingface.co/facebook/hubert-base-ls960),
[Chinese HuBERT large](https://huggingface.co/TencentGameMate/chinese-hubert-large)
and [multilingual HuBERT](https://huggingface.co/voidful/mhubert-base).
Check each checkpoint’s terms for your intended use. The Python package
itself is provided under the [MIT license](LICENSE).

## Development

`python -m unittest discover -s test -v` runs offline checks without downloading
weights. The two CLI examples above exercise the actual models.
