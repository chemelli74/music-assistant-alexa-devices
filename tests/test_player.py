"""Tests for the Alexa Devices player."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Coroutine, Iterator
from datetime import UTC, datetime
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest
from aioamazondevices.exceptions import CannotConnect, CannotRetrieveData
from aioamazondevices.structures import AmazonMediaControls, AmazonMediaState, AmazonVolumeState
from music_assistant_models.enums import PlaybackState
from music_assistant_models.errors import PlayerCommandFailed
from music_assistant_models.player import PlayerMedia

from alexa_devices.companion import CompanionSkillApi
from alexa_devices.constants import CONF_ALEXA_LANGUAGE
from alexa_devices.player import AlexaDevicesPlayer
from tests.common import MockProvider, create_mock_config
from tests.conftest import SERIAL, FakeSkillApi, amazon_device

STREAM_URL = "http://ma/flow/1.mp3"
OPEN_SCREEN = '{"status": "ok", "pageLive": true}'
CLOSED_SCREEN = '{"status": "ok", "pageLive": false}'


@pytest.fixture
def language() -> str:
    """Return the configured Alexa language."""
    return "en-US"


@pytest.fixture
def player(skill_api: FakeSkillApi, language: str) -> Iterator[AlexaDevicesPlayer]:
    """Return a player whose provider has a mocked Amazon API and the fake skill API."""
    provider = cast("Any", MockProvider("alexa_devices", instance_id="alexa_devices--1"))
    provider.mass.config.get_base_player_config.return_value = create_mock_config("Echo")
    provider.mass.streams.resolve_stream_url = AsyncMock(return_value=STREAM_URL)
    provider.config = MagicMock()
    provider.config.get_value.side_effect = {CONF_ALEXA_LANGUAGE: language}.get
    provider.api = MagicMock()
    provider.api.send_media_command = AsyncMock()
    provider.api.set_device_volume = AsyncMock()
    provider.api.call_alexa_text_command = AsyncMock()
    provider.companion = CompanionSkillApi(
        skill_api.session, skill_api.url, None, None, logging.getLogger("test")
    )
    alexa_player = AlexaDevicesPlayer(provider, amazon_device())
    with patch.object(alexa_player, "update_state"):
        yield alexa_player


def _amazon_api(player: AlexaDevicesPlayer) -> MagicMock:
    return cast("MagicMock", cast("Any", player.provider).api)


@pytest.mark.parametrize(
    ("language", "command"),
    [
        pytest.param("en-US", "ask music assistant to play audio", id="english"),
        pytest.param("it-IT", "chiedi a music assistant di riprodurre audio", id="italian"),
        pytest.param("xx-XX", "ask music assistant to play audio", id="unknown_language"),
    ],
)
async def test_play_media_pushes_url_and_opens_skill(
    player: AlexaDevicesPlayer, skill_api: FakeSkillApi, command: str
) -> None:
    """The stream url goes to the skill, then a voice command opens the skill."""
    await player.play_media(PlayerMedia(uri="x", title="Song", artist="Artist"))

    assert skill_api.requests == [
        (
            "/ma/push-url",
            {
                "streamUrl": STREAM_URL,
                "title": "Song",
                "artist": "Artist",
                "album": None,
                "imageUrl": None,
                "playerId": SERIAL,
                "canSkipSpeech": True,
            },
        )
    ]
    _amazon_api(player).call_alexa_text_command.assert_awaited_once_with(player.device, command)
    assert player.playback_state == PlaybackState.PLAYING


async def test_play_media_on_open_screen_skips_voice_command(
    player: AlexaDevicesPlayer, skill_api: FakeSkillApi
) -> None:
    """A skill whose screen is open takes the new track without a voice command."""
    skill_api.push_answer = OPEN_SCREEN

    await player.play_media(PlayerMedia(uri="x", title="Song"))

    _amazon_api(player).call_alexa_text_command.assert_not_awaited()


@pytest.mark.parametrize(
    ("method", "intent", "utterance"),
    [
        pytest.param("pause", "AMAZON.PauseIntent", "pause", id="pause"),
        pytest.param("play", "AMAZON.ResumeIntent", "resume", id="resume"),
    ],
)
async def test_pause_resume_without_open_screen_use_skill_intent(
    player: AlexaDevicesPlayer,
    skill_api: FakeSkillApi,
    method: str,
    intent: str,
    utterance: str,
) -> None:
    """Without an open screen, pause/resume are voice commands from the skill's intents."""
    skill_api.intents = {
        "invocationName": "music assistant",
        "intents": [{"intent": intent, "utterances": [utterance, "other"]}],
    }
    await player.play_media(PlayerMedia(uri="x", title="Song"))
    _amazon_api(player).call_alexa_text_command.reset_mock()

    await getattr(player, method)()

    assert "/ma/control" not in skill_api.paths
    _amazon_api(player).call_alexa_text_command.assert_awaited_once_with(
        player.device, f"music assistant {utterance}"
    )


@pytest.mark.parametrize(
    ("method", "command", "state"),
    [
        pytest.param("pause", "pause", PlaybackState.PAUSED, id="pause"),
        pytest.param("play", "resume", PlaybackState.PLAYING, id="resume"),
    ],
)
async def test_pause_resume_go_to_open_screen(
    player: AlexaDevicesPlayer,
    skill_api: FakeSkillApi,
    method: str,
    command: str,
    state: PlaybackState,
) -> None:
    """Once the skill keeps its screen open, pause/resume go to the screen."""
    skill_api.push_answer = OPEN_SCREEN
    await player.play_media(PlayerMedia(uri="x", title="Song"))

    await getattr(player, method)()

    assert skill_api.requests[-1] == (
        "/ma/control",
        {"playerId": SERIAL, "command": command, "canSkipSpeech": True},
    )
    _amazon_api(player).call_alexa_text_command.assert_not_awaited()
    assert player.playback_state == state


@pytest.mark.parametrize(
    ("control_answer", "control_status"),
    [
        pytest.param(CLOSED_SCREEN, 200, id="screen_closed"),
        pytest.param("down", 500, id="skill_api_error"),
    ],
)
async def test_pause_falls_back_to_voice_command(
    player: AlexaDevicesPlayer,
    skill_api: FakeSkillApi,
    control_answer: str,
    control_status: int,
) -> None:
    """A closed screen or failing skill API falls back to the voice command."""
    skill_api.push_answer = CLOSED_SCREEN
    skill_api.control_answer = control_answer
    skill_api.control_status = control_status
    await player.play_media(PlayerMedia(uri="x", title="Song"))
    _amazon_api(player).call_alexa_text_command.reset_mock()

    await player.pause()

    _amazon_api(player).call_alexa_text_command.assert_awaited_once_with(player.device, "pause")


async def test_stop_uses_device_stop(player: AlexaDevicesPlayer) -> None:
    """Stop is a native Alexa stop, no voice command needed."""
    await player.stop()

    _amazon_api(player).send_media_command.assert_awaited_once_with(
        player.device, AmazonMediaControls.Stop
    )
    assert player.playback_state == PlaybackState.IDLE


async def test_no_metadata_pushed_after_stop(
    player: AlexaDevicesPlayer, skill_api: FakeSkillApi
) -> None:
    """After stop, metadata of playback through another protocol stays away from the skill."""
    await player.play_media(PlayerMedia(uri="x", title="Song"))
    await player.stop()
    skill_api.requests.clear()
    mass = cast("Any", player.provider).mass
    mass.create_task.reset_mock()
    attached = MagicMock(current_media=PlayerMedia(uri="y", title="Elsewhere"))
    with patch.object(AlexaDevicesPlayer, "player", new_callable=PropertyMock) as attached_player:
        attached_player.return_value = attached
        player.on_player_media_updated()

    mass.create_task.assert_not_called()
    assert skill_api.requests == []


async def test_volume_set(player: AlexaDevicesPlayer) -> None:
    """The volume level is sent to the device as-is (0-100)."""
    await player.volume_set(42)

    _amazon_api(player).set_device_volume.assert_awaited_once_with(player.device, 42)
    assert player.volume_level == 42


@pytest.mark.parametrize("error", [CannotConnect("down"), CannotRetrieveData("bad")])
async def test_amazon_error_fails_command(player: AlexaDevicesPlayer, error: Exception) -> None:
    """Library errors surface as a failed player command."""
    _amazon_api(player).set_device_volume.side_effect = error

    with pytest.raises(PlayerCommandFailed):
        await player.volume_set(42)


@pytest.mark.parametrize(
    ("player_state", "expected"),
    [
        pytest.param("PLAYING", PlaybackState.PLAYING, id="playing"),
        pytest.param("PAUSED", PlaybackState.PAUSED, id="paused"),
        pytest.param("IDLE", PlaybackState.IDLE, id="idle"),
        pytest.param(None, PlaybackState.IDLE, id="no_session"),
    ],
)
def test_pushed_media_state(
    player: AlexaDevicesPlayer, player_state: str | None, expected: PlaybackState
) -> None:
    """Pushed media states set the playback state and elapsed time."""
    updated_at = datetime(2026, 10, 13, 12, 0, tzinfo=UTC)
    player.update_media(
        AmazonMediaState(
            player_state=player_state,
            now_playing_url=None,
            now_playing_title=None,
            now_playing_line1=None,
            now_playing_line2=None,
            next_enabled=False,
            previous_enabled=False,
            pause_enabled=True,
            seek_forward_enabled=False,
            seek_back_enabled=False,
            shuffle_enabled=False,
            repeat_enabled=False,
            media_length=None,
            media_position=30,
            media_position_updated_at=updated_at,
            media_provider=None,
            media_provider_url=None,
        )
    )

    assert player.playback_state == expected
    assert player.elapsed_time == 30
    assert player.elapsed_time_last_updated == updated_at.timestamp()


def test_pushed_volume_state(player: AlexaDevicesPlayer) -> None:
    """Pushed volume states set volume and mute."""
    player.update_volume(AmazonVolumeState(volume=35, is_muted=True))

    assert player.volume_level == 35
    assert player.volume_muted is True


@pytest.mark.parametrize(
    ("device", "available"),
    [
        pytest.param(amazon_device(online=True), True, id="online"),
        pytest.param(amazon_device(online=False), False, id="offline"),
        pytest.param(None, False, id="removed"),
    ],
)
def test_device_refresh_availability(
    player: AlexaDevicesPlayer, device: Any, *, available: bool
) -> None:
    """Refreshed device data sets the availability."""
    player.update_device(device)

    assert player.available is available


def _report_metadata(
    player: AlexaDevicesPlayer, title: str, artist: str
) -> Coroutine[Any, Any, None]:
    """Report new metadata on the attached player and return the upload it starts."""
    return _report_media(player, PlayerMedia(uri="x", title=title, artist=artist))


def _report_media(player: AlexaDevicesPlayer, media: PlayerMedia) -> Coroutine[Any, Any, None]:
    """Report new media on the attached player and return the upload it starts, if any."""
    mass = cast("Any", player.provider).mass
    mass.create_task.reset_mock()
    attached = MagicMock(player_id=SERIAL, current_media=media)
    with patch.object(AlexaDevicesPlayer, "player", new_callable=PropertyMock) as attached_player:
        attached_player.return_value = attached
        player.on_player_media_updated()
    return cast("Coroutine[Any, Any, None]", mass.create_task.call_args.args[0])


async def _update_metadata(player: AlexaDevicesPlayer, title: str, artist: str) -> None:
    """Report new metadata on the attached player and run the upload it starts."""
    await _report_metadata(player, title, artist)


async def test_metadata_update_pushes_each_change_once(
    player: AlexaDevicesPlayer, skill_api: FakeSkillApi
) -> None:
    """Changed title and artist reach the skill even when their joined text is the same."""
    await player.play_media(PlayerMedia(uri="x", title="Song"))
    skill_api.requests.clear()

    await _update_metadata(player, "A-B", "C")
    await _update_metadata(player, "A", "B-C")
    await _update_metadata(player, "A", "B-C")

    assert [(body["title"], body["artist"]) for _, body in skill_api.requests if body] == [
        ("A-B", "C"),
        ("A", "B-C"),
    ]


async def test_metadata_back_to_earlier_title_during_upload(
    player: AlexaDevicesPlayer, skill_api: FakeSkillApi
) -> None:
    """Metadata that returns to the uploaded title while another upload runs still wins."""
    await player.play_media(PlayerMedia(uri="x", title="Song"))
    await _update_metadata(player, "A", "Artist")
    skill_api.requests.clear()

    await asyncio.gather(
        _report_metadata(player, "B", "Artist"), _report_metadata(player, "A", "Artist")
    )

    assert [body["title"] for _, body in skill_api.requests if body] == ["B", "A"]


async def test_metadata_of_replaced_stream_is_dropped(
    player: AlexaDevicesPlayer, skill_api: FakeSkillApi
) -> None:
    """Metadata still waiting when a new stream starts never reaches the skill."""
    await player.play_media(PlayerMedia(uri="x", title="Song"))
    upload = _report_metadata(player, "Old", "Artist")
    cast("Any", player.provider).mass.streams.resolve_stream_url.return_value = "http://ma/2.mp3"
    await player.play_media(PlayerMedia(uri="y", title="New"))
    skill_api.requests.clear()

    await upload

    assert skill_api.requests == []


def _pushed(skill_api: FakeSkillApi) -> dict[str, Any]:
    """Return the body of the last /ma/push-url request."""
    path, body = skill_api.requests[-1]
    assert path == "/ma/push-url"
    assert body is not None
    return body


async def test_new_track_carries_its_queue_item_and_timing(
    player: AlexaDevicesPlayer, skill_api: FakeSkillApi
) -> None:
    """A new track tells the skill its queue item, duration and position in the item."""
    await player.play_media(
        PlayerMedia(uri="x", title="t", queue_item_id="item-2", duration=225, elapsed_time=42)
    )

    body = _pushed(skill_api)
    assert body["queueItemId"] == "item-2"
    assert body["durationMs"] == 225000
    assert body["elapsedMs"] == 42000


async def test_media_outside_a_queue_sends_no_timing(
    player: AlexaDevicesPlayer, skill_api: FakeSkillApi
) -> None:
    """Media without a queue item, duration or position sends the same fields as before."""
    await player.play_media(PlayerMedia(uri="x", title="t"))

    assert not {"queueItemId", "durationMs", "elapsedMs"} & _pushed(skill_api).keys()


async def test_metadata_upload_names_its_player_and_carries_timing(
    player: AlexaDevicesPlayer, skill_api: FakeSkillApi
) -> None:
    """A track change in the flow stream tells the skill which Echo it is for, and its timing."""
    await player.play_media(PlayerMedia(uri="x", title="Song"))

    await _report_media(
        player,
        PlayerMedia(uri="y", title="Next", queue_item_id="item-2", duration=180, elapsed_time=3),
    )

    body = _pushed(skill_api)
    assert body["playerId"] == SERIAL
    assert body["queueItemId"] == "item-2"
    assert body["durationMs"] == 180000
    assert body["elapsedMs"] == 3000


async def test_radio_song_gets_its_own_position(
    player: AlexaDevicesPlayer, skill_api: FakeSkillApi
) -> None:
    """A radio song with a duration is at its own position, not at how long the station played."""
    await player.play_media(PlayerMedia(uri="x", title="Station"))

    await _report_media(
        player,
        PlayerMedia(uri="r", title="Song", queue_item_id="item-2", duration=200, elapsed_time=12),
    )

    body = _pushed(skill_api)
    assert body["durationMs"] == 200000
    assert body["elapsedMs"] == 12000


@pytest.mark.parametrize(
    ("state", "low", "high"),
    [
        pytest.param(PlaybackState.PLAYING, 14900, 15500, id="playing"),
        pytest.param(PlaybackState.PAUSED, 10000, 10000, id="paused"),
    ],
)
async def test_position_runs_on_only_while_playing(
    player: AlexaDevicesPlayer,
    skill_api: FakeSkillApi,
    state: PlaybackState,
    low: int,
    high: int,
) -> None:
    """While the Echo plays, the position is carried forward from when it was last updated."""
    await player.play_media(PlayerMedia(uri="x", title="Song"))
    media = PlayerMedia(
        uri="y",
        title="t",
        queue_item_id="item-2",
        duration=225,
        elapsed_time=10,
        elapsed_time_last_updated=time.time() - 5,
    )

    with patch.object(
        AlexaDevicesPlayer, "playback_state", new_callable=PropertyMock, return_value=state
    ):
        await _report_media(player, media)

    assert low <= _pushed(skill_api)["elapsedMs"] <= high


async def test_same_metadata_for_a_new_queue_item_is_uploaded_again(
    player: AlexaDevicesPlayer, skill_api: FakeSkillApi
) -> None:
    """A track queued twice in a row is a new item: its timing starts over, so it is sent."""
    await player.play_media(PlayerMedia(uri="x", title="Song"))
    skill_api.requests.clear()

    await _report_media(player, PlayerMedia(uri="y", title="Same", queue_item_id="item-2"))
    await _report_media(player, PlayerMedia(uri="y", title="Same", queue_item_id="item-2"))
    assert len(skill_api.requests) == 1

    await _report_media(player, PlayerMedia(uri="y", title="Same", queue_item_id="item-3"))
    assert len(skill_api.requests) == 2


async def test_moving_position_alone_is_not_uploaded_again(
    player: AlexaDevicesPlayer, skill_api: FakeSkillApi
) -> None:
    """The same queue item at a later position is no new metadata for the skill."""
    await player.play_media(PlayerMedia(uri="x", title="Song"))
    skill_api.requests.clear()

    for elapsed in (3, 8):
        await _report_media(
            player,
            PlayerMedia(uri="y", title="Same", queue_item_id="item-2", elapsed_time=elapsed),
        )

    assert len(skill_api.requests) == 1
