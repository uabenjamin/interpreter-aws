from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

from .audio_io import (
    AudioUnavailableError,
    MicrophoneCapture,
    SpeakerPlayback,
    get_default_devices,
)
from .aws_clients import (
    build_clients,
    import_translate_terminology,
    verify_aws_access,
    verify_aws_services,
)
from .config import AppConfig
from .polly_client import PollyService
from .transcribe_stream import TranscriptUpdate, TranscribeStreamer
from .translate_client import TranslateService


LOGGER = logging.getLogger(__name__)
SENTENCE_ENDINGS = (".", "?", "!", "。", "？", "！")


@dataclass(slots=True)
class QueuedUtterance:
    sequence_id: int
    english_text: str


class InterpreterApp:
    def __init__(self, config: AppConfig) -> None:
        self._config = config

    async def run(self) -> None:
        clients = build_clients(self._config)
        translate = TranslateService(
            clients.translate_client,
            self._config.translate_source_language,
            self._config.translate_target_language,
            self._config.translate_terminology_name,
        )
        polly = PollyService(
            clients.polly_client,
            self._config.polly_voice_id,
            self._config.polly_engine,
            self._config.polly_output_format,
            self._config.polly_sample_rate_hz,
        )
        transcribe = TranscribeStreamer(
            clients.transcribe_client,
            self._config.source_language_code,
            self._config.sample_rate_hz,
        )
        speaker = SpeakerPlayback(
            self._config.sample_rate_hz,
            self._config.playback_drain_ms,
            self._config.playback_target_rms,
            self._config.playback_max_gain,
        )

        devices = get_default_devices()
        LOGGER.info("Using microphone: %s", devices.default_microphone)
        LOGGER.info("Using speaker: %s", devices.default_speaker)
        LOGGER.info(
            "Listening continuously. Use Control-C to stop. Command-C usually "
            "copies text and does not stop terminal apps on macOS."
        )
        transcript_queue: asyncio.Queue[TranscriptUpdate] = asyncio.Queue()
        utterance_queue: asyncio.Queue[QueuedUtterance | None] = asyncio.Queue()
        microphone = MicrophoneCapture(
            sample_rate_hz=self._config.sample_rate_hz,
            chunk_frames=self._config.chunk_frames,
        )

        async def audio_source() -> AsyncIterator[bytes]:
            async for chunk in microphone.chunks():
                yield chunk

        stream_ready = asyncio.Event()
        stream_task = asyncio.create_task(
            transcribe.stream_audio(audio_source(), transcript_queue, stream_ready)
        )
        playback_task = asyncio.create_task(
            self._translation_playback_worker(
                utterance_queue,
                translate,
                polly,
                speaker,
            )
        )

        try:
            await self._wait_for_stream_ready(stream_task, stream_ready)
            await microphone.start()
            await self._continuous_listen_loop(
                transcript_queue,
                utterance_queue,
                stream_task,
                playback_task,
            )
        finally:
            await microphone.stop()
            done, _ = await asyncio.wait({stream_task}, timeout=5)
            if stream_task in done:
                await stream_task
            else:
                stream_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await stream_task
            await utterance_queue.put(None)
            with contextlib.suppress(asyncio.CancelledError):
                await playback_task

    async def doctor(self) -> None:
        try:
            devices = get_default_devices()
        except AudioUnavailableError as exc:
            LOGGER.warning("Audio device check failed: %s", exc)
        else:
            LOGGER.info("Default microphone: %s", devices.default_microphone)
            LOGGER.info("Default speaker: %s", devices.default_speaker)
        identity = await verify_aws_access(self._config)
        LOGGER.info("AWS account: %s", identity["account"])
        LOGGER.info("AWS ARN: %s", identity["arn"])
        if self._config.translate_terminology_name:
            LOGGER.info(
                "Translate terminology: %s",
                self._config.translate_terminology_name,
            )
        LOGGER.info("Running low-cost AWS service probes.")
        service_checks = await verify_aws_services(self._config)
        LOGGER.info("Translate probe OK: %s", service_checks["translate"])
        LOGGER.info("Polly probe OK: %s", service_checks["polly"])
        LOGGER.info("Transcribe probe OK: %s", service_checks["transcribe"])

    async def import_terminology(self) -> None:
        result = await import_translate_terminology(self._config)
        LOGGER.info("%s", result)

    async def _continuous_listen_loop(
        self,
        transcript_queue: asyncio.Queue[TranscriptUpdate],
        utterance_queue: asyncio.Queue[QueuedUtterance | None],
        stream_task: asyncio.Task[None],
        playback_task: asyncio.Task[None],
    ) -> None:
        finalized_segments: list[str] = []
        seen_result_ids: set[str] = set()
        last_activity = time.monotonic()
        utterance_started_at: float | None = None
        last_partial_text = ""
        last_final_at: float | None = None
        last_final_ended_sentence = False
        next_sequence_id = 1

        while True:
            now = time.monotonic()
            if playback_task.done():
                await playback_task
                raise RuntimeError("Playback worker stopped unexpectedly.")

            if finalized_segments and last_final_at is not None:
                if (
                    last_final_ended_sentence
                    and now - last_final_at
                    >= (self._config.sentence_end_grace_ms / 1000)
                ):
                    next_sequence_id = await self._flush_utterance(
                        finalized_segments,
                        utterance_queue,
                        next_sequence_id,
                    )
                    utterance_started_at = None
                    last_final_at = None
                    last_final_ended_sentence = False
                    last_partial_text = ""
                    continue
                if now - last_activity >= (self._config.silence_timeout_ms / 1000):
                    next_sequence_id = await self._flush_utterance(
                        finalized_segments,
                        utterance_queue,
                        next_sequence_id,
                    )
                    utterance_started_at = None
                    last_final_at = None
                    last_final_ended_sentence = False
                    last_partial_text = ""
                    continue
                if (
                    utterance_started_at is not None
                    and now - utterance_started_at
                    >= (self._config.max_turn_ms / 1000)
                ):
                    next_sequence_id = await self._flush_utterance(
                        finalized_segments,
                        utterance_queue,
                        next_sequence_id,
                    )
                    utterance_started_at = None
                    last_final_at = None
                    last_final_ended_sentence = False
                    last_partial_text = ""
                    continue

            if stream_task.done():
                await stream_task
                raise RuntimeError("Transcribe stream ended unexpectedly.")

            try:
                update = await asyncio.wait_for(transcript_queue.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue

            now = time.monotonic()
            last_activity = now
            if utterance_started_at is None:
                utterance_started_at = now

            (
                last_partial_text,
                last_final_at,
                last_final_ended_sentence,
            ) = self._record_transcript_update(
                update,
                finalized_segments,
                seen_result_ids,
                last_partial_text,
                last_final_at,
            )

    async def _flush_utterance(
        self,
        finalized_segments: list[str],
        utterance_queue: asyncio.Queue[QueuedUtterance | None],
        sequence_id: int,
    ) -> int:
        english_text = " ".join(finalized_segments).strip()
        finalized_segments.clear()
        if not english_text:
            return sequence_id
        if utterance_queue.qsize() >= 2:
            LOGGER.warning(
                "Playback queue backlog is %s utterances. Translation audio may lag.",
                utterance_queue.qsize(),
            )
        await utterance_queue.put(
            QueuedUtterance(sequence_id=sequence_id, english_text=english_text)
        )
        LOGGER.info("[queued-en %s] %s", sequence_id, english_text)
        return sequence_id + 1

    async def _translation_playback_worker(
        self,
        utterance_queue: asyncio.Queue[QueuedUtterance | None],
        translate: TranslateService,
        polly: PollyService,
        speaker: SpeakerPlayback,
    ) -> None:
        while True:
            utterance = await utterance_queue.get()
            if utterance is None:
                return

            try:
                LOGGER.info("[final-en %s] %s", utterance.sequence_id, utterance.english_text)

                translate_started = time.monotonic()
                mandarin_text = await translate.translate_text(utterance.english_text)
                translate_elapsed_ms = (time.monotonic() - translate_started) * 1000
                LOGGER.info("[zh %s] %s", utterance.sequence_id, mandarin_text)

                polly_started = time.monotonic()
                speech = await polly.synthesize(mandarin_text)
                polly_elapsed_ms = (time.monotonic() - polly_started) * 1000
                LOGGER.info(
                    "Latencies[%s]: translate=%.0fms polly=%.0fms",
                    utterance.sequence_id,
                    translate_elapsed_ms,
                    polly_elapsed_ms,
                )

                await speaker.play_float_audio(speech.audio, speech.sample_rate_hz)
            except Exception:
                LOGGER.exception(
                    "Failed while processing utterance %s.",
                    utterance.sequence_id,
                )
            finally:
                utterance_queue.task_done()

    async def _wait_for_stream_ready(
        self,
        stream_task: asyncio.Task[None],
        ready_event: asyncio.Event,
    ) -> None:
        while not ready_event.is_set():
            if stream_task.done():
                await stream_task
                raise RuntimeError("Transcribe stream ended before it became ready.")
            try:
                await asyncio.wait_for(ready_event.wait(), timeout=0.1)
            except asyncio.TimeoutError:
                continue

    def _record_transcript_update(
        self,
        update: TranscriptUpdate,
        finalized_segments: list[str],
        seen_result_ids: set[str],
        last_partial_text: str,
        last_final_at: float | None,
    ) -> tuple[str, float | None, bool]:
        if update.is_partial:
            if update.text != last_partial_text:
                LOGGER.info("[partial-en] %s", update.text)
                return update.text, last_final_at, False
            return last_partial_text, last_final_at, False

        if update.result_id and update.result_id in seen_result_ids:
            return last_partial_text, last_final_at, False
        if update.result_id:
            seen_result_ids.add(update.result_id)
        finalized_segments.append(update.text)
        LOGGER.info("[segment-en] %s", update.text)
        return (
            last_partial_text,
            time.monotonic(),
            update.text.rstrip().endswith(SENTENCE_ENDINGS),
        )
