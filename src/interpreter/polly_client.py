from __future__ import annotations

import asyncio
import io
import re
from dataclasses import dataclass
from xml.sax.saxutils import escape

import numpy as np
import soundfile as sf


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])|(?<=[.?!])\s+")
_MID_SENTENCE_BREAK_RE = re.compile(r"([,，;；:：])")


@dataclass(slots=True)
class SynthesizedSpeech:
    audio: np.ndarray
    sample_rate_hz: int


def build_mandarin_ssml(text: str) -> str:
    normalized = " ".join(text.split())
    sentences = [segment.strip() for segment in _SENTENCE_SPLIT_RE.split(normalized) if segment.strip()]
    if not sentences:
        sentences = [normalized]

    rendered_sentences: list[str] = []
    for sentence in sentences:
        escaped = escape(sentence)
        escaped = _MID_SENTENCE_BREAK_RE.sub(
            lambda match: f'{match.group(1)}<break time="160ms"/>',
            escaped,
        )
        rendered_sentences.append(f"<s>{escaped}</s>")

    body = "".join(rendered_sentences)
    return (
        '<speak><prosody rate="94%" volume="medium">'
        f"{body}"
        "</prosody></speak>"
    )


class PollyService:
    def __init__(
        self,
        client: object,
        voice_id: str,
        engine: str,
        output_format: str,
        sample_rate_hz: int,
    ) -> None:
        self._client = client
        self._voice_id = voice_id
        self._engine = engine
        self._output_format = output_format
        self._sample_rate_hz = sample_rate_hz

    async def synthesize(self, text: str) -> SynthesizedSpeech:
        ssml = build_mandarin_ssml(text)

        def _synthesize() -> SynthesizedSpeech:
            response = self._client.synthesize_speech(
                Text=ssml,
                TextType="ssml",
                VoiceId=self._voice_id,
                Engine=self._engine,
                OutputFormat=self._output_format,
                SampleRate=str(self._sample_rate_hz),
            )
            audio_bytes = response["AudioStream"].read()
            if self._output_format == "pcm":
                pcm = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
                return SynthesizedSpeech(
                    audio=pcm.reshape(-1, 1) / 32768.0,
                    sample_rate_hz=self._sample_rate_hz,
                )

            audio, sample_rate_hz = sf.read(
                io.BytesIO(audio_bytes),
                dtype="float32",
                always_2d=True,
            )
            return SynthesizedSpeech(audio=audio, sample_rate_hz=int(sample_rate_hz))

        return await asyncio.to_thread(_synthesize)
