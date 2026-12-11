"""Professional CLI for Cadence Conversation Intelligence."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Optional

# Ensure backend/ is importable regardless of cwd
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import typer
from rich.console import Console
from rich.table import Table

from app.config import settings
from app.services.ami_corpus import (
    fetch_ami_samples,
    get_cached_ami_bundle,
    list_cached_ami_samples,
)
from app.services.audio_utils import normalize_to_wav_16k_mono
from app.services.diarization import align_transcript_with_diarization, diarize_audio
from app.services.evaluation import compute_asr_metrics, compute_der
from app.services.model_manager import model_manager
from app.services.structured_output import extract_meeting_intelligence
from app.services.transcription import transcribe_audio
from app.services.tts_engine import synthesize_briefing, synthesize_text

cli = typer.Typer(help="Cadence Conversation Intelligence CLI (AMI Meeting Corpus)")
console = Console()


@cli.command("preload-models")
def cmd_preload() -> None:
    """Download ONNX diarization and Kokoro TTS models locally."""
    console.print("[bold cyan]Preloading ONNX Diarization & Kokoro TTS models...[/bold cyan]")
    assets = model_manager.preload_onnx_assets()
    console.print(assets)


@cli.command("download-ami")
def cmd_download_ami(
    count: int = typer.Option(3, help="Number of AMI meetings to stream and cache."),
    subset: str = typer.Option("ihm", help="AMI subset: ihm or sdm."),
    split: str = typer.Option("test", help="Dataset split: test or validation."),
    clip_seconds: int = typer.Option(90, help="Duration in seconds per cached sample."),
) -> None:
    """Stream and cache real AMI Meeting Corpus clips with ground-truth transcripts and RTTM."""
    console.print(f"[bold cyan]Streaming {count} AMI ({subset}/{split}) clips ({clip_seconds}s)...[/bold cyan]")
    samples = fetch_ami_samples(count=count, subset=subset, split=split, clip_seconds=clip_seconds)
    table = Table(title="Cached AMI Meeting Corpus Samples")
    table.add_column("Meeting ID")
    table.add_column("Duration")
    table.add_column("Speakers")
    table.add_column("Turns")
    for s in samples:
        table.add_row(s.ami_meeting_id, f"{s.duration_sec:.1f}s", ", ".join(s.speakers), str(s.utterance_count))
    console.print(table)


@cli.command("analyze")
def cmd_analyze(
    audio_path: Path = typer.Argument(..., exists=True, help="Path to meeting audio file."),
    whisper_model: str = typer.Option("base", help="Whisper model size."),
    diarizer: str = typer.Option("sherpa", help="Diarizer: sherpa | acoustic_fallback | pyannote."),
    llm_provider: str = typer.Option("auto", help="Structured output provider."),
    tts_briefing: bool = typer.Option(True, help="Also generate Stage 5 audio briefing."),
    output_dir: Path = typer.Option(settings.exports_dir, help="Directory for output artifacts."),
) -> None:
    """Run full 5-stage Conversation Intelligence pipeline on any audio file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    norm_wav = output_dir / f"{audio_path.stem}_16k.wav"
    normalize_to_wav_16k_mono(audio_path, norm_wav)

    console.print("[bold]Stage 1:[/bold] Transcribing...")
    asr = transcribe_audio(norm_wav, model_size=whisper_model)
    console.print(f"  -> {len(asr.words)} words in {asr.processing_sec:.2f}s (RTF={asr.rtf})")

    console.print("[bold]Stage 2:[/bold] Diarizing & Aligning...")
    turns, diar_sec, used_diar = diarize_audio(norm_wav, engine=diarizer)
    segments, stats = align_transcript_with_diarization(asr, turns)
    console.print(f"  -> {len(stats)} speakers, {len(segments)} segments ({used_diar}, {diar_sec:.2f}s)")

    console.print("[bold]Stage 3:[/bold] Generating Structured Intelligence...")
    intel, prov, mname, intel_sec = extract_meeting_intelligence(
        segments, stats, title=audio_path.stem, provider=llm_provider
    )
    console.print(f"  -> {prov} ({mname}) in {intel_sec:.2f}s")

    out_json = output_dir / f"{audio_path.stem}_intelligence.json"
    out_json.write_text(
        json.dumps(
            {
                "speaker_stats": [s.model_dump() for s in stats],
                "segments": [s.model_dump() for s in segments],
                "intelligence": intel.model_dump(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    console.print(f"[green]Saved structured JSON:[/green] {out_json}")

    if tts_briefing:
        console.print("[bold]Stage 5:[/bold] Synthesizing Audio Briefing...")
        out_wav = output_dir / f"{audio_path.stem}_briefing.wav"
        dur, eng, voice, _ = asyncio.run(synthesize_briefing(intel, output_path=out_wav))
        console.print(f"[green]Saved briefing WAV ({dur:.1f}s via {eng}/{voice}):[/green] {out_wav}")


@cli.command("benchmark")
def cmd_benchmark(
    meeting_id: Optional[str] = typer.Option(None, help="AMI meeting ID (defaults to all cached samples)."),
    whisper_model: str = typer.Option("base", help="Whisper model size."),
    diarizer: str = typer.Option("sherpa", help="Diarizer engine."),
) -> None:
    """Evaluate Stage 1 (WER/CER) and Stage 2 (Collar-aware DER) on cached AMI sample(s)."""
    samples = list_cached_ami_samples()
    if not samples:
        console.print("[yellow]No cached AMI samples found. Downloading 2 clips now...[/yellow]")
        samples = fetch_ami_samples(count=2, clip_seconds=90)

    targets = [s for s in samples if not meeting_id or s.ami_meeting_id == meeting_id]
    if not targets:
        raise typer.BadParameter(f"Meeting ID '{meeting_id}' not in cached AMI samples.")

    table = Table(title=f"AMI Benchmark Results ({whisper_model} + {diarizer})")
    table.add_column("Meeting")
    table.add_column("Dur (s)")
    table.add_column("WER %")
    table.add_column("CER %")
    table.add_column("DER %")
    table.add_column("Miss / FA / Conf")
    table.add_column("RTF")

    for s in targets:
        bundle = get_cached_ami_bundle(s.ami_meeting_id)
        wav_path = Path(bundle["wav_path"])
        asr = transcribe_audio(wav_path, model_size=whisper_model)
        turns, diar_sec, _ = diarize_audio(
            wav_path, engine=diarizer, num_speakers=len(bundle.get("speakers", [])) or None
        )
        asr_m = compute_asr_metrics(bundle.get("reference_text", ""), asr.text)
        ref_turns = [(float(t["start"]), float(t["end"]), str(t["speaker"])) for t in bundle["turns"]]
        hyp_turns = [(t.start, t.end, t.speaker) for t in turns]
        der_m = compute_der(ref_turns, hyp_turns, collar=0.25)
        total_t = asr.processing_sec + diar_sec
        rtf = round(total_t / max(float(bundle["duration_sec"]), 0.01), 3)

        table.add_row(
            s.ami_meeting_id,
            f"{bundle['duration_sec']:.1f}",
            f"{asr_m['wer'] * 100:.1f}%",
            f"{asr_m['cer'] * 100:.1f}%",
            f"{der_m['der'] * 100:.1f}%",
            f"{der_m['missed_speech_rate']*100:.1f}% / {der_m['false_alarm_rate']*100:.1f}% / {der_m['speaker_confusion_rate']*100:.1f}%",
            f"{rtf:.3f}x",
        )
    console.print(table)


@cli.command("tts")
def cmd_tts(
    text: str = typer.Argument(..., help="Text to synthesize."),
    engine: str = typer.Option("kokoro", help="kokoro | edge"),
    voice: str = typer.Option("af_heart", help="Voice ID."),
    out: Path = typer.Option(settings.exports_dir / "tts_out.wav", help="Output WAV path."),
) -> None:
    """Synthesize speech from text."""
    dur, eng, v = asyncio.run(synthesize_text(text, output_path=out, engine=engine, voice=voice))
    console.print(f"[green]Synthesized {dur:.2f}s via {eng}/{v}:[/green] {out}")


@cli.command("serve")
def cmd_serve(host: str = "0.0.0.0", port: int = 8000, reload: bool = False) -> None:
    """Start the FastAPI backend server."""
    import uvicorn

    uvicorn.run("app.main:app", host=host, port=port, reload=reload, app_dir=str(BACKEND_DIR))


if __name__ == "__main__":
    cli()
