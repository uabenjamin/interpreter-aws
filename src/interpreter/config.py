from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class AppConfig:
    command: str
    aws_region: str
    source_language_code: str
    translate_source_language: str
    translate_target_language: str
    translate_terminology_name: str | None
    translate_terminology_file: Path | None
    polly_voice_id: str
    polly_engine: str
    polly_output_format: str
    polly_sample_rate_hz: int
    sample_rate_hz: int
    chunk_duration_ms: int
    silence_timeout_ms: int
    sentence_end_grace_ms: int
    playback_drain_ms: int
    playback_target_rms: float
    playback_max_gain: float
    max_turn_ms: int

    @property
    def chunk_frames(self) -> int:
        return int(self.sample_rate_hz * (self.chunk_duration_ms / 1000))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="interpreter",
        description="Local macOS CLI English-to-Mandarin interpreter MVP.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=("run", "doctor", "stop", "status", "import-terminology"),
        help="Run the interpreter loop, verify local setup, or control a running instance.",
    )
    parser.add_argument(
        "--region",
        default=os.getenv("AWS_REGION", os.getenv("AWS_DEFAULT_REGION", "us-west-2")),
        help="AWS region for Transcribe, Translate, and Polly.",
    )
    parser.add_argument(
        "--source-language-code",
        default=os.getenv("INTERPRETER_SOURCE_LANGUAGE_CODE", "en-US"),
        help="Amazon Transcribe language code.",
    )
    parser.add_argument(
        "--translate-source-language",
        default=os.getenv("INTERPRETER_TRANSLATE_SOURCE_LANGUAGE", "en"),
        help="Amazon Translate source language code.",
    )
    parser.add_argument(
        "--translate-target-language",
        default=os.getenv("INTERPRETER_TRANSLATE_TARGET_LANGUAGE", "zh"),
        help="Amazon Translate target language code.",
    )
    parser.add_argument(
        "--translate-terminology-name",
        default=os.getenv("INTERPRETER_TRANSLATE_TERMINOLOGY_NAME"),
        help="Optional Amazon Translate custom terminology name for domain-specific terms.",
    )
    parser.add_argument(
        "--translate-terminology-file",
        type=Path,
        default=(
            Path(os.getenv("INTERPRETER_TRANSLATE_TERMINOLOGY_FILE"))
            if os.getenv("INTERPRETER_TRANSLATE_TERMINOLOGY_FILE")
            else None
        ),
        help="Local CSV, TSV, or TMX file to upload with the import-terminology command.",
    )
    parser.add_argument(
        "--polly-voice-id",
        default=os.getenv("INTERPRETER_POLLY_VOICE_ID", "Zhiyu"),
        help="Amazon Polly voice ID.",
    )
    parser.add_argument(
        "--polly-engine",
        default=os.getenv("INTERPRETER_POLLY_ENGINE", "neural"),
        help="Amazon Polly engine.",
    )
    parser.add_argument(
        "--polly-output-format",
        default=os.getenv("INTERPRETER_POLLY_OUTPUT_FORMAT", "ogg_vorbis"),
        choices=("ogg_vorbis", "pcm"),
        help="Amazon Polly output format. ogg_vorbis at 24 kHz sounds best for this CLI.",
    )
    parser.add_argument(
        "--polly-sample-rate-hz",
        type=int,
        default=int(os.getenv("INTERPRETER_POLLY_SAMPLE_RATE_HZ", "24000")),
        help="Amazon Polly output sample rate in Hz.",
    )
    parser.add_argument(
        "--sample-rate-hz",
        type=int,
        default=int(os.getenv("INTERPRETER_SAMPLE_RATE_HZ", "16000")),
        help="Audio sample rate used for mic capture and Polly playback.",
    )
    parser.add_argument(
        "--chunk-duration-ms",
        type=int,
        default=int(os.getenv("INTERPRETER_CHUNK_DURATION_MS", "20")),
        help="Mic capture chunk size in milliseconds.",
    )
    parser.add_argument(
        "--silence-timeout-ms",
        type=int,
        default=int(os.getenv("INTERPRETER_SILENCE_TIMEOUT_MS", "500")),
        help="Stop a turn after this much inactivity following final text.",
    )
    parser.add_argument(
        "--sentence-end-grace-ms",
        type=int,
        default=int(os.getenv("INTERPRETER_SENTENCE_END_GRACE_MS", "250")),
        help="End a turn quickly after finalized sentence-ending punctuation.",
    )
    parser.add_argument(
        "--playback-drain-ms",
        type=int,
        default=int(os.getenv("INTERPRETER_PLAYBACK_DRAIN_MS", "250")),
        help="Extra time to wait after playback before listening resumes.",
    )
    parser.add_argument(
        "--playback-target-rms",
        type=float,
        default=float(os.getenv("INTERPRETER_PLAYBACK_TARGET_RMS", "0.14")),
        help="Target RMS loudness for translated playback normalization.",
    )
    parser.add_argument(
        "--playback-max-gain",
        type=float,
        default=float(os.getenv("INTERPRETER_PLAYBACK_MAX_GAIN", "1.8")),
        help="Maximum gain multiplier for translated playback normalization.",
    )
    parser.add_argument(
        "--max-turn-ms",
        type=int,
        default=int(os.getenv("INTERPRETER_MAX_TURN_MS", "20000")),
        help="Hard cap for a single listening turn.",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> AppConfig:
    args = build_parser().parse_args(argv)
    return AppConfig(
        command=args.command,
        aws_region=args.region,
        source_language_code=args.source_language_code,
        translate_source_language=args.translate_source_language,
        translate_target_language=args.translate_target_language,
        translate_terminology_name=args.translate_terminology_name,
        translate_terminology_file=args.translate_terminology_file,
        polly_voice_id=args.polly_voice_id,
        polly_engine=args.polly_engine,
        polly_output_format=args.polly_output_format,
        polly_sample_rate_hz=args.polly_sample_rate_hz,
        sample_rate_hz=args.sample_rate_hz,
        chunk_duration_ms=args.chunk_duration_ms,
        silence_timeout_ms=args.silence_timeout_ms,
        sentence_end_grace_ms=args.sentence_end_grace_ms,
        playback_drain_ms=args.playback_drain_ms,
        playback_target_rms=args.playback_target_rms,
        playback_max_gain=args.playback_max_gain,
        max_turn_ms=args.max_turn_ms,
    )
