"""Inspect a WAV, list presets or encode a local clip."""
import argparse
import json
from pathlib import Path
import wave

from .audio import HubertTokenizer, EncodecTokenizer
from .audio.model.hubert_model.configuration_hubert import CONFIG as HUBERT
from .audio.model.encodec_model.configuration_encodec import CONFIG as ENCODEC
from .audio.model.semanticodec_model.configuration_semanticodec import CONFIG as SEMANTIC

VOCODER = "hubert_layer6_code100"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Before going offline, run --check-cache --config encodec_24k_6bps --decode. "
               "Add --offline when encoding to prevent downloads.",
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="List supported presets. Use --check-cache for local files.")
    action.add_argument("--check-cache", action="store_true", help="List local file status. With --config, exit 1 for missing or invalid files.")
    action.add_argument("--inspect", type=Path, metavar="WAV", help="Inspect a PCM WAV without dependencies")
    action.add_argument("--encode", type=Path, metavar="FILE", help="Run HuBERT or EnCodec")
    parser.add_argument("--config", help="Preset (encoding default: encodec_24k_6bps)",
                        choices=list(HUBERT) + list(ENCODEC))
    parser.add_argument("--out-dir", type=Path, help="New folder for units.json and optional decoded.wav")
    parser.add_argument("--decode", action="store_true", help="Also synthesize a WAV")
    parser.add_argument("--model", help="Local Transformers model directory or Hub ID")
    parser.add_argument("--assets", type=Path, help="Directory for HuBERT centers and vocoder files")
    parser.add_argument("--offline", action="store_true", help="Use local files and cached weights only")
    args = parser.parse_args(argv)
    if args.list:
        for name in HUBERT:
            mode = "encode + decode" if name == VOCODER else "encode only"
            print(f"{name}  16000 Hz  {mode}")
        for name, kbps in ENCODEC.items():
            print(f"{name}  24000 Hz  {kbps:g} kbps  encode + decode")
        print("Optional SemantiCodec (Python API only):", ", ".join(SEMANTIC))
        return
    if args.inspect:
        try:
            with wave.open(str(args.inspect), "rb") as wav:
                frames, rate = wav.getnframes(), wav.getframerate()
                if not frames:
                    raise ValueError("empty WAV")
                print(f"{args.inspect.name}: {rate} Hz, {wav.getnchannels()} channel(s), "
                      f"{frames} samples per channel, {frames / rate:.2f} s")
        except (OSError, wave.Error, EOFError, ValueError) as error:
            parser.error(f"Cannot read PCM WAV: {error}")
        return

    if args.check_cache:
        from .cache import check_cache
        if args.model and not args.config:
            parser.error("Use --config with --model to identify the preset.")
        for name in [args.config] if args.config else [*HUBERT, *ENCODEC]:
            if args.decode and name in HUBERT and name != VOCODER:
                issues = ["encode only"]
            else:
                issues = check_cache(name, args.model, args.assets, args.decode)
            print(f"{name}: " + ("; ".join(issues) if issues else "files found"))
            if args.config and issues:
                parser.exit(1)
        return

    args.config = args.config or "encodec_24k_6bps"
    if not args.encode.is_file():
        parser.error(f"No such audio file: {args.encode}")
    if not args.out_dir or args.out_dir.exists():
        parser.error("Choose a new --out-dir. Existing paths are never replaced.")
    if args.decode and args.config in HUBERT and args.config != VOCODER:
        parser.error("This HuBERT preset is encode-only. Remove --decode or use hubert_layer6_code100.")
    try:
        import soundfile as sf
        options = {"local_files_only": args.offline}
        if args.model:
            options["model"] = args.model
        if args.config in HUBERT:
            tokenizer = HubertTokenizer(args.config, cache_dir=args.assets, **options)
        else:
            tokenizer = EncodecTokenizer(args.config, **options)
        codes, state = tokenizer.encode_file(args.encode)
        output = tokenizer.decode(codes if state is None else state) if args.decode else None
        shape = list(codes.shape) if hasattr(codes, "shape") else [len(codes)]
        info = {"config": args.config, "sampling_rate": tokenizer.sampling_rate, "shape": shape,
                "units": codes.tolist() if hasattr(codes, "tolist") else codes}
        args.out_dir.mkdir(parents=True)
        (args.out_dir / "units.json").write_text(json.dumps(info) + "\n", encoding="utf-8")
        if output is not None:
            sf.write(args.out_dir / "decoded.wav", output, tokenizer.sampling_rate)
        print(f"{args.config}: {shape} at {tokenizer.sampling_rate} Hz. Saved to {args.out_dir}.")
    except ImportError as error:
        parser.error(f"{error}. Install audio dependencies with pip install '.[audio]'.")
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
