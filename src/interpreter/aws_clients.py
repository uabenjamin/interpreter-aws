from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

import boto3
from amazon_transcribe.client import TranscribeStreamingClient
from amazon_transcribe.handlers import TranscriptResultStreamHandler

from .config import AppConfig
from .error_handling import UserFacingError


@dataclass(slots=True)
class AwsClients:
    boto_session: boto3.session.Session
    translate_client: object
    polly_client: object
    transcribe_client: TranscribeStreamingClient


def build_clients(config: AppConfig) -> AwsClients:
    session = boto3.session.Session(region_name=config.aws_region)
    return AwsClients(
        boto_session=session,
        translate_client=session.client("translate", region_name=config.aws_region),
        polly_client=session.client("polly", region_name=config.aws_region),
        transcribe_client=TranscribeStreamingClient(region=config.aws_region),
    )


async def verify_aws_access(config: AppConfig) -> dict[str, str]:
    session = boto3.session.Session(region_name=config.aws_region)

    def _load_identity() -> dict[str, str]:
        sts = session.client("sts", region_name=config.aws_region)
        response = sts.get_caller_identity()
        return {
            "account": response["Account"],
            "arn": response["Arn"],
            "user_id": response["UserId"],
        }

    return await asyncio.to_thread(_load_identity)


class _DiscardingTranscriptHandler(TranscriptResultStreamHandler):
    async def handle_transcript_event(self, transcript_event: object) -> None:
        return None


async def verify_aws_services(config: AppConfig) -> dict[str, str]:
    clients = build_clients(config)

    async def _probe_translate() -> str:
        def _call() -> str:
            request = {
                "Text": "hello",
                "SourceLanguageCode": config.translate_source_language,
                "TargetLanguageCode": config.translate_target_language,
            }
            if config.translate_terminology_name:
                request["TerminologyNames"] = [config.translate_terminology_name]
            response = clients.translate_client.translate_text(**request)
            return response["TranslatedText"]

        return await asyncio.to_thread(_call)

    async def _probe_polly() -> str:
        def _call() -> int:
            response = clients.polly_client.synthesize_speech(
                Text="<speak><prosody rate=\"92%\">你好，欢迎使用翻译器。</prosody></speak>",
                TextType="ssml",
                VoiceId=config.polly_voice_id,
                Engine=config.polly_engine,
                OutputFormat=config.polly_output_format,
                SampleRate=str(config.polly_sample_rate_hz),
            )
            audio_bytes = response["AudioStream"].read()
            return len(audio_bytes)

        byte_count = await asyncio.to_thread(_call)
        return f"{byte_count} bytes"

    async def _probe_transcribe() -> str:
        stream = await clients.transcribe_client.start_stream_transcription(
            language_code=config.source_language_code,
            media_sample_rate_hz=config.sample_rate_hz,
            media_encoding="pcm",
        )
        handler = _DiscardingTranscriptHandler(stream.output_stream)
        silence_samples = max(int(config.sample_rate_hz * 0.1), 1)
        silence_chunk = b"\x00\x00" * silence_samples

        async def _send_silence() -> None:
            await stream.input_stream.send_audio_event(audio_chunk=silence_chunk)
            await stream.input_stream.end_stream()

        await asyncio.wait_for(
            asyncio.gather(_send_silence(), handler.handle_events()),
            timeout=10,
        )
        return "stream opened and closed cleanly"

    translated_text, polly_result, transcribe_result = await asyncio.gather(
        _probe_translate(),
        _probe_polly(),
        _probe_transcribe(),
    )
    return {
        "translate": translated_text,
        "polly": polly_result,
        "transcribe": transcribe_result,
    }


async def import_translate_terminology(config: AppConfig) -> str:
    if not config.translate_terminology_name:
        raise UserFacingError(
            "Set --translate-terminology-name when using import-terminology."
        )
    if config.translate_terminology_file is None:
        raise UserFacingError(
            "Set --translate-terminology-file to a local CSV, TSV, or TMX file."
        )

    terminology_path = config.translate_terminology_file.expanduser().resolve()
    if not terminology_path.is_file():
        raise UserFacingError(f"Terminology file not found: {terminology_path}")

    suffix = terminology_path.suffix.lower()
    if suffix == ".csv":
        format_name = "CSV"
    elif suffix == ".tsv":
        format_name = "TSV"
    elif suffix == ".tmx":
        format_name = "TMX"
    else:
        raise UserFacingError(
            "Unsupported terminology file format. Use .csv, .tsv, or .tmx."
        )

    session = boto3.session.Session(region_name=config.aws_region)

    def _import() -> str:
        translate = session.client("translate", region_name=config.aws_region)
        with terminology_path.open("rb") as handle:
            response = translate.import_terminology(
                Name=config.translate_terminology_name,
                MergeStrategy="OVERWRITE",
                TerminologyData={
                    "File": handle.read(),
                    "Format": format_name,
                },
            )
        return response["TerminologyProperties"]["Name"]

    terminology_name = await asyncio.to_thread(_import)
    return (
        f"Imported terminology {terminology_name} from {terminology_path}."
    )
