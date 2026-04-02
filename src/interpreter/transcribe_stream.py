from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from dataclasses import dataclass

from amazon_transcribe.handlers import TranscriptResultStreamHandler


@dataclass(slots=True)
class TranscriptUpdate:
    text: str
    is_partial: bool
    result_id: str | None


class QueueingTranscriptHandler(TranscriptResultStreamHandler):
    def __init__(self, output_stream: object, queue: asyncio.Queue[TranscriptUpdate]) -> None:
        super().__init__(output_stream)
        self._queue = queue

    async def handle_transcript_event(self, transcript_event: object) -> None:
        for result in transcript_event.transcript.results:
            if not result.alternatives:
                continue
            text = result.alternatives[0].transcript.strip()
            if not text:
                continue
            await self._queue.put(
                TranscriptUpdate(
                    text=text,
                    is_partial=result.is_partial,
                    result_id=getattr(result, "result_id", None),
                )
            )


class TranscribeStreamer:
    def __init__(
        self,
        client: object,
        language_code: str,
        sample_rate_hz: int,
    ) -> None:
        self._client = client
        self._language_code = language_code
        self._sample_rate_hz = sample_rate_hz

    async def stream_audio(
        self,
        audio_source: AsyncIterator[bytes],
        transcript_queue: asyncio.Queue[TranscriptUpdate],
        ready_event: asyncio.Event | None = None,
    ) -> None:
        stream = await self._client.start_stream_transcription(
            language_code=self._language_code,
            media_sample_rate_hz=self._sample_rate_hz,
            media_encoding="pcm",
        )
        if ready_event is not None:
            ready_event.set()
        handler = QueueingTranscriptHandler(stream.output_stream, transcript_queue)

        async def write_audio() -> None:
            try:
                async for chunk in audio_source:
                    await stream.input_stream.send_audio_event(audio_chunk=chunk)
            finally:
                with contextlib.suppress(Exception):
                    await stream.input_stream.end_stream()

        await asyncio.gather(write_audio(), handler.handle_events())
