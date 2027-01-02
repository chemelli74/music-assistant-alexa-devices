"""Tests for the companion skill API client."""

from __future__ import annotations

import logging
from unittest.mock import patch

import aiohttp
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


async def test_request_retried_once_on_closed_keepalive(skill_api: FakeSkillApi) -> None:
    """A pooled connection the skill server closed while idle is retried on a fresh one."""
    companion = _companion(skill_api)
    real_request = skill_api.session.request
    calls = 0

    def flaky_request(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise aiohttp.ServerDisconnectedError
        return real_request(*args, **kwargs)  # type: ignore[arg-type]

    with patch.object(skill_api.session, "request", side_effect=flaky_request):
        await companion.push_url({"streamUrl": "http://ma/1.mp3"})

    assert calls == 2
    assert skill_api.paths == ["/ma/push-url"]


async def test_unreachable_skill_is_not_retried(skill_api: FakeSkillApi) -> None:
    """A skill server that can't be reached at all fails at once."""
    companion = _companion(skill_api, "http://127.0.0.1:9")
    calls = 0
    real_request = skill_api.session.request

    def counting_request(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        return real_request(*args, **kwargs)  # type: ignore[arg-type]

    with (
        patch.object(skill_api.session, "request", side_effect=counting_request),
        pytest.raises(aiohttp.ClientConnectorError),
    ):
        await companion.push_url({"streamUrl": "http://ma/1.mp3"})

    assert calls == 1
