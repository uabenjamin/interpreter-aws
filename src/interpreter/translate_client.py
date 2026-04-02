from __future__ import annotations

import asyncio
import logging


LOGGER = logging.getLogger(__name__)


class TranslateService:
    def __init__(
        self,
        client: object,
        source_language_code: str,
        target_language_code: str,
        terminology_name: str | None = None,
    ) -> None:
        self._client = client
        self._source_language_code = source_language_code
        self._target_language_code = target_language_code
        self._terminology_name = terminology_name

    async def translate_text(self, text: str) -> str:
        def _translate() -> str:
            request = {
                "Text": text,
                "SourceLanguageCode": self._source_language_code,
                "TargetLanguageCode": self._target_language_code,
            }
            if self._terminology_name:
                request["TerminologyNames"] = [self._terminology_name]

            response = self._client.translate_text(
                **request,
            )
            applied_terminologies = response.get("AppliedTerminologies", [])
            if applied_terminologies:
                applied = applied_terminologies[0]
                LOGGER.info(
                    "Applied terminology %s to %s matched term(s).",
                    applied.get("Name", self._terminology_name),
                    len(applied.get("Terms", [])),
                )
            return response["TranslatedText"]

        return await asyncio.to_thread(_translate)
