"""Command-line interface for the speech pipeline."""

import logging
import sys
from pathlib import Path
from typing import Optional

import click

from . import catalog
from .config import Config, PIPELINE_MODES, MODE_DIARIZE
from .devices import DEVICES

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def _size(size_bytes: float) -> str:
    if size_bytes >= 1e9:
        return f"{size_bytes / 1e9:.1f} GB"
    return f"{size_bytes / 1e6:.0f} MB"


def _apply_overrides(
    config: Config,
    mode: Optional[str] = None,
    asr_model: Optional[str] = None,
    diarization_model: Optional[str] = None,
    language: Optional[str] = None,
) -> Config:
    if mode:
        config.mode = mode
    if asr_model:
        config.asr_model = asr_model
    if diarization_model:
        config.diarization_model = diarization_model
    if language:
        config.language = None if language.lower() == "auto" else language.lower()
    return config


# Options shared by `process` and `batch`.
def _model_options(function):
    options = [
        click.option('--asr-model', '--whisper-model', '-w', 'asr_model', default=None,
                     help='Speech model, e.g. whisper-large-v3, whisper-large-v3-turbo, '
                          'cohere-transcribe-2. See `speech-pipeline models`.'),
        click.option('--diarization-model', '--pyannote-model', 'diarization_model', default=None,
                     help='Speaker model (diarize mode only), e.g. pyannote-community-1, '
                          'nemotron-3-diarization.'),
        click.option('--language', '-l', default=None,
                     help='Language code of the speech, e.g. en, de, zh (default: detect).'),
        click.option('--min-speakers', type=click.IntRange(min=1),
                     help='Minimum number of speakers (diarize mode only)'),
        click.option('--max-speakers', type=click.IntRange(min=1),
                     help='Maximum number of speakers (diarize mode only)'),
        click.option('--device', type=click.Choice(list(DEVICES)),
                     help='Device to run models on (default: the best available)'),
    ]
    for option in reversed(options):
        function = option(function)
    return function


@click.group()
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.option('--quiet', '-q', is_flag=True, help='Enable quiet mode')
def cli(verbose: bool, quiet: bool) -> None:
    """Speech recognition and speaker diarization pipeline."""
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    elif quiet:
        logging.getLogger().setLevel(logging.WARNING)


@cli.command()
@click.argument('input_file', type=click.Path(exists=True, path_type=Path))
@click.option('--mode', '-m',
              type=click.Choice(list(PIPELINE_MODES)),
              default=None,
              help='Stages to run: transcribe (text only), timestamps (text + '
                   'timestamps), diarize (full pipeline with speakers). '
                   'Default: PIPELINE_MODE from config, else diarize.')
@click.option('--output', '-o', type=click.Path(path_type=Path), help='Output file path')
@click.option('--format', '-f', 'output_format',
              type=click.Choice(['txt', 'srt', 'vtt', 'json', 'maxqda', 'nvivo']),
              default=None, help='Output format (default: txt for transcribe, srt otherwise). '
                                 'maxqda also suits ATLAS.ti.')
@_model_options
@click.option('--speaker-label-prefix', '--speaker-label',
              type=str,
              help='Prefix for speaker labels (default: value from config)')
@click.option('--config', type=click.Path(exists=True, path_type=Path),
              help='Configuration file path')
@click.option('--start', type=click.FloatRange(min=0), default=0.0,
              help='Start processing at this many seconds into the media (default: 0)')
@click.option('--duration', '-d', type=click.FloatRange(min=0, min_open=True), default=None,
              help='Only process this many seconds (default: until the end). '
                   'Output timestamps still match the original media.')
def process(
    input_file: Path,
    mode: Optional[str],
    output: Optional[Path],
    output_format: Optional[str],
    asr_model: Optional[str],
    diarization_model: Optional[str],
    language: Optional[str],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
    device: Optional[str],
    speaker_label_prefix: Optional[str],
    config: Optional[Path],
    start: float,
    duration: Optional[float],
) -> None:
    """Process an audio or video file (transcription, timestamps, and/or speakers)."""
    try:
        from .audio import probe, validate_clip
        from .export import default_output_path, file_extension
        validate_clip(start, duration)
        probe(input_file)  # fail on unreadable media before any model is loaded
        # Imported here so `info`/`models`/`setup` don't pay for loading torch.
        from .pipeline import SpeechPipeline

        pipeline_config = Config.from_env(str(config) if config else None)
        _apply_overrides(pipeline_config, mode, asr_model, diarization_model, language)
        if output_format:
            pipeline_config.output_format = output_format
        if speaker_label_prefix:
            pipeline_config.speaker_labels = speaker_label_prefix

        logger.info("Initializing speech pipeline...")
        pipeline = SpeechPipeline(config=pipeline_config, device=device)

        resolved_format = pipeline_config.effective_output_format()
        if output is None:
            output = default_output_path(input_file, resolved_format)
        elif output.suffix.lower() != file_extension(resolved_format):
            output = output.with_suffix(file_extension(resolved_format))

        logger.info(f"Processing {input_file}...")
        result = pipeline.process(
            str(input_file),
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            output_path=str(output),
            output_format=resolved_format,
            start=start,
            duration=duration,
        )

        click.echo("\n✅ Processing completed!")
        click.echo(f"🧭 Mode: {pipeline.config.mode}")
        click.echo(f"📁 Input: {input_file}")
        click.echo(f"📄 Output: {output}")
        click.echo(f"🤖 Speech model: {pipeline.config.asr_spec.name}")
        if result.language:
            click.echo(f"🌐 Language: {result.language}")
        if start or duration is not None:
            click.echo(f"✂️  Clip: {start:g}s to {start + result.total_duration:.2f}s")
        click.echo(f"⏱️  Duration: {result.total_duration:.2f}s")
        click.echo(f"🧩 Segments: {len(result.segments)}")

        if pipeline.config.mode != MODE_DIARIZE:
            return

        click.echo(f"🎭 Speaker model: {pipeline.config.diarization_spec.name}")
        click.echo(f"👥 Speakers: {len(result.speakers)}")

        stats = result.get_speaker_stats()
        click.echo("\n📊 Speaker Statistics:")
        for speaker, data in stats.items():
            click.echo(f"  {speaker}: {data['total_time']:.1f}s ({data['percentage']:.1f}%) "
                       f"- {data['segments_count']} segments, {data['word_count']} words")

    except Exception as e:
        logger.error(f"Processing failed: {e}")
        sys.exit(1)


@cli.command()
@click.argument('input_dir', type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option('--output-dir', type=click.Path(file_okay=False, path_type=Path))
@click.option('--mode', type=click.Choice(list(PIPELINE_MODES)), default=None)
@click.option('--chunk-length', type=float, default=None, hidden=True)
@_model_options
def batch(
    input_dir: Path,
    output_dir: Optional[Path],
    mode: Optional[str],
    chunk_length: Optional[float],
    asr_model: Optional[str],
    diarization_model: Optional[str],
    language: Optional[str],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
    device: Optional[str],
) -> None:
    """Process supported audio/video files in INPUT_DIR (non-recursively)."""
    from .audio import probe
    from .batch import discover_inputs, output_names

    try:
        if chunk_length is not None:
            click.echo(
                "Note: --chunk-length is ignored. Each file is now processed in one "
                "piece, which keeps speaker labels consistent over the whole file."
            )
        inputs = discover_inputs(input_dir)
        if not inputs:
            raise ValueError(f"No supported audio/video files found in {input_dir}")
        config = _apply_overrides(Config.from_env(), mode, asr_model, diarization_model, language)
        config.output_format = 'txt' if config.mode == 'transcribe' else 'srt'
        config.validate()
        for source in inputs:
            probe(source)
        from .pipeline import SpeechPipeline
        pipeline = SpeechPipeline(config=config, device=device)
        destination = (output_dir or input_dir / 'output') / f'final_{config.output_format}'
        destination.mkdir(parents=True, exist_ok=True)
        for source, name in zip(inputs, output_names(inputs, config.output_format)):
            output = destination / name
            click.echo(f"Processing {source.name}")
            pipeline.process(
                str(source),
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                output_path=str(output),
                output_format=config.output_format,
            )
            click.echo(f"Saved {output}")
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc


@cli.command()
@click.argument('input_file', type=click.Path(exists=True, path_type=Path))
def info(input_file: Path) -> None:
    """Get information about an audio or video file."""
    try:
        from .audio import probe

        metadata = probe(input_file)
        click.echo(f"📁 File: {input_file}")
        if metadata.duration:
            click.echo(f"⏱️  Duration: {metadata.duration:.2f}s ({metadata.duration/60:.1f} minutes)")
        else:
            click.echo("⏱️  Duration: not stated in the file")
        click.echo(f"🎚️  Audio: {metadata.codec}, {metadata.sample_rate} Hz, "
                   f"{metadata.channels} channel(s)")
        if metadata.has_video or metadata.audio_streams > 1:
            click.echo(f"Audio tracks: {metadata.audio_streams}; the first one is used")
        click.echo(f"📊 Size: {input_file.stat().st_size / (1024*1024):.1f} MB")
        click.echo("✅ Format: Supported")

    except Exception as e:
        click.echo(f"❌ Error analyzing file: {e}")
        sys.exit(1)


@cli.group(invoke_without_command=True)
@click.pass_context
def models(ctx: click.Context) -> None:
    """List the models, or download and remove them."""
    if ctx.invoked_subcommand is not None:
        return
    from .store import ModelStore

    store = ModelStore()
    headings = {catalog.ASR: "🤖 Speech models", catalog.DIARIZATION: "🎭 Speaker models (diarize mode)"}
    for kind, heading in headings.items():
        click.echo(heading + ":")
        for spec in catalog.all_models(kind):
            found = store.find(spec)
            state = {None: "", "cache": "installed (Hugging Face cache)"}.get(
                found.source if found else None, "installed"
            )
            click.echo(f"  {spec.id:26} {_size(spec.size_bytes):>8}  {state:30} {spec.summary}")
        click.echo("")
    click.echo(f"Models folder: {store.models_dir}")
    click.echo("Download one with: speech-pipeline models download <id>")


@models.command("download")
@click.argument('model_id')
@click.option('--token', default=None,
              help='Hugging Face access token, for models whose terms must be accepted '
                   '(default: HUGGINGFACE_TOKEN from .env).')
def models_download(model_id: str, token: Optional[str]) -> None:
    """Download a model. This is the only command that uses the internet."""
    from .store import DownloadError, ModelStore

    try:
        spec = catalog.get(model_id)
        store = ModelStore()
        found = store.find(spec)
        if found is not None:
            click.echo(f"{spec.name} is already installed: {found.path}")
            return
        token = token or Config.from_env().huggingface_token
        if spec.gated and not token:
            raise click.ClickException(
                f"{spec.name} needs a Hugging Face access token: accept the terms at "
                f"https://huggingface.co/{spec.repo}, then pass --token or set "
                "HUGGINGFACE_TOKEN."
            )
        click.echo(f"Downloading {spec.name} (about {_size(spec.size_bytes)}) from "
                   f"huggingface.co/{spec.repo}")
        with click.progressbar(length=max(1, spec.size_bytes), label=spec.id) as bar:
            def progress(done: int, total: int) -> None:
                if total:
                    bar.length = total
                bar.update(max(0, done - bar.pos))
            path = store.download(spec, token=token, progress=progress)
        click.echo(f"✅ Saved to {path}")
    except (DownloadError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@models.command("remove")
@click.argument('model_id')
def models_remove(model_id: str) -> None:
    """Delete a downloaded model."""
    from .store import ModelStore

    try:
        spec = catalog.get(model_id)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    store = ModelStore()
    found = store.find(spec)
    if found is None:
        click.echo(f"{spec.name} is not installed.")
    elif not found.removable:
        click.echo(f"{spec.name} is not in the models folder ({found.path}); leaving it alone.")
    else:
        store.remove(spec)
        click.echo(f"Removed {spec.name}.")


@cli.command()
def app() -> None:
    """Open the desktop app."""
    from speech_app.__main__ import main as run_app

    run_app([])


@cli.command()
def setup() -> None:
    """Setup guide for first-time users."""
    click.echo("🚀 Speech Pipeline Setup Guide")
    click.echo("=" * 40)

    click.echo("\nMost people only need the desktop app:")
    click.echo("   uv run speech-app")
    click.echo("It downloads models, processes files and exports results, all from its window.")

    click.echo("\nFor the command line:")
    click.echo("\n1. Install (creates .venv automatically):")
    click.echo("   uv sync")

    click.echo("\n2. Download a speech model, and a speaker model for diarize mode:")
    click.echo("   uv run speech-pipeline models")
    click.echo("   uv run speech-pipeline models download whisper-large-v3-turbo")
    click.echo("   uv run speech-pipeline models download nemotron-3-diarization")
    click.echo("   pyannote-community-1 needs a free Hugging Face token: accept the terms at")
    click.echo("   https://huggingface.co/pyannote/speaker-diarization-community-1 and pass --token")

    click.echo("\n3. Process audio or video. No FFmpeg install and no internet are needed:")
    click.echo("   uv run speech-pipeline process input.mp4 --mode transcribe   # text only")
    click.echo("   uv run speech-pipeline process input.mp4 --mode timestamps   # subtitles, no speakers")
    click.echo("   uv run speech-pipeline process input.mp4 --output output.srt # with speakers")

    click.echo("\n📚 For more info, see README.md")


def main() -> None:
    """Entry point for the CLI."""
    # Windows gives redirected output an old code page, which has no emoji.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    cli()


if __name__ == '__main__':
    main()
