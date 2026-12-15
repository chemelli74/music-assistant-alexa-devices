"""Tests for the companion skill API client."""

from __future__ import annotations

import logging

import pytest
from music_assistant_models.errors import ActionUnavailable

from alexa_devices.companion import CompanionSkillApi
from tests.conftest import SERIAL, FakeSkillApi


def _companion(skill_api: FakeSkillApi, url: str | None = None) -> CompanionSkillApi:
    return CompanionSkillApi(
        skill_api.session, url or skill_api.url, None, None, logging.getLogger("test")
    )


async def test_failed_request_hides_credentials(
    skill_api: FakeSkillApi, caplog: pytest.LogCaptureFixture
) -> None:
    """A user and password in the API url or echoed in the reply stay out of the error and log."""
    skill_api.control_status = 500
    skill_api.control_answer = "bad login user:secret"
    companion = _companion(skill_api, skill_api.url.replace("http://", "http://user:secret@"))

    with pytest.raises(ActionUnavailable) as err:
        await companion.control(SERIAL, "pause")

    assert "Status code: 500" in str(err.value)
    for text in (str(err.value), caplog.text):
        assert "secret" not in text
        assert "user" not in text


async def test_invalid_intents_reply_is_retried(skill_api: FakeSkillApi) -> None:
    """An intents reply that is not an object is not cached, the next command asks again."""
    skill_api.intents = ["not", "an", "object"]
    companion = _companion(skill_api)

    assert await companion.get_intent_utterance("AMAZON.PauseIntent", "pause") == "pause"

    skill_api.intents = {
        "invocationName": "music assistant",
        "intents": [{"intent": "AMAZON.PauseIntent", "utterances": ["hold on"]}],
    }
    assert (
        await companion.get_intent_utterance("AMAZON.PauseIntent", "pause")
        == "music assistant hold on"
    )
    assert skill_api.paths == ["/alexa/intents", "/alexa/intents"]


async def test_empty_intents_reply_is_cached(skill_api: FakeSkillApi) -> None:
    """A skill without intents is asked once, the default command is used from then on."""
    skill_api.intents = {"invocationName": "music assistant", "intents": []}
    companion = _companion(skill_api)

    assert await companion.get_intent_utterance("AMAZON.PauseIntent", "pause") == "pause"
    assert await companion.get_intent_utterance("AMAZON.PauseIntent", "pause") == "pause"

    assert skill_api.paths == ["/alexa/intents"]
