"""Inspect offline inputs without fetching files or deserializing checkpoints."""
import json
from pathlib import Path

from .audio.model.encodec_model.configuration_encodec import DEFAULT_MODEL
from .audio.model.hubert_model.configuration_hubert import _PRESETS, VOCODER_FILES
from .audio.model.hubert_model.assets import asset


def _directory(model):
    path = Path(model)
    if path.is_dir():
        return path
    if path.is_absolute() or str(model).startswith("."):
        raise ValueError(f"missing directory {model}")
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        raise ValueError("install huggingface_hub or supply --model /path/to/checkpoint") from None
    file = try_to_load_from_cache(str(model), "config.json")
    if not isinstance(file, str):
        raise ValueError(f"missing cached config.json for {model}")
    return Path(file).parent


def _read(folder, name):
    path = folder / name
    if not path.is_file():
        raise ValueError(f"missing {name}")
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise ValueError(f"invalid {name}") from None
    if not isinstance(obj, dict):
        raise ValueError(f"invalid {name}")
    return obj


def _check_weight(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"missing or empty {path.name}")
    with path.open("rb") as stream:
        if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError(f"{path.name} is a Git LFS pointer, fetch the actual weights")


def _weights(folder):
    for name in ("model.safetensors", "pytorch_model.bin"):
        if (folder / name).is_file():
            return _check_weight(folder / name)
        index = name + ".index.json"
        if (folder / index).is_file():
            mapping = _read(folder, index).get("weight_map")
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError(f"invalid weight_map in {index}")
            if any(not isinstance(s, str) or not s or Path(s).name != s or s == ".."
                   for s in mapping.values()):
                raise ValueError(f"invalid shard name in {index}")
            for shard in sorted(set(mapping.values())):
                _check_weight(folder / shard)
            return
    raise ValueError("missing model.safetensors, pytorch_model.bin or shard index")


def _model_files(preset, model):
    hubert = preset in _PRESETS
    folder = _directory(model)
    config = _read(folder, "config.json")
    expected = "hubert" if hubert else "encodec"
    if config.get("model_type") != expected:
        raise ValueError(f"expected model_type={expected} in config.json")
    if hubert:
        _read(folder, "preprocessor_config.json")
    elif (config.get("sampling_rate", 24000) != 24000 or config.get("audio_channels", 1) != 1
          or config.get("chunk_length_s") is not None):
        raise ValueError("expected unchunked 24 kHz mono EnCodec")
    _weights(folder)


def check_cache(preset, model=None, assets=None, decode=False):
    """Return missing or invalid inputs. Do not load models, processors or pickle files."""
    issues = []
    if preset in _PRESETS:
        default, centers, *_ = _PRESETS[preset]
        for filename in [centers, *(VOCODER_FILES if decode else ())]:
            try:
                asset(filename, assets, local_files_only=True)
            except FileNotFoundError:
                issues.append(f"missing {filename}")
            except (ValueError, OSError) as error:
                issues.append(str(error))
    else:
        default = DEFAULT_MODEL
    try:
        _model_files(preset, model or default)
    except (ValueError, OSError) as error:
        issues.append(str(error))
    return issues
