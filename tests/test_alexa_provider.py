"""Tests for the Alexa Devices provider."""

from __future__ import annotations

from collections.abc import Coroutine, Iterator
from dataclasses import replace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import meteorjson
import pytest
from aioamazondevices.exceptions import (
    CannotAuthenticate,
    CannotConnect,
    CannotRetrieveData,
    NoOnlineDevicesError,
)
from aioamazondevices.structures import AmazonVolumeState
from music_assistant_models.errors import (
    LoginFailed,
    MusicAssistantError,
    ProviderUnavailableError,
)

from alexa_devices.constants import CONF_API_URL, CONF_LOGIN_DATA
from alexa_devices.player import AlexaDevicesPlayer
from alexa_devices.provider import AlexaDevicesProvider
from music_assistant.constants import CONF_USERNAME
from tests.common import create_mock_config
from tests.conftest import SERIAL, FakeSkillApi, amazon_device

LOGIN_DATA = {"site": "https://www.amazon.it"}
GROUP_SERIAL = "GROUP0000000001"
NO_SKILL_SERIAL = "G0910000000000CD"


@pytest.fixture
def amazon_api_class() -> Iterator[MagicMock]:
    """Mock the aioamazondevices API class."""
    with patch("alexa_devices.provider.AmazonEchoApi") as api_class:
        yield api_class


@pytest.fixture
def amazon_api(amazon_api_class: MagicMock) -> MagicMock:
    """Mock the aioamazondevices API, with one supported device and two unsupported."""
    api: MagicMock = amazon_api_class.return_value
    api.login.login_mode_stored_data = AsyncMock(return_value=LOGIN_DATA)
    api.get_devices_data = AsyncMock(
        return_value={
            SERIAL: amazon_device(SERIAL),
            GROUP_SERIAL: amazon_device(GROUP_SERIAL, voice_control_supported=False),
            NO_SKILL_SERIAL: amazon_device(NO_SKILL_SERIAL, capabilities=("AUDIO_PLAYER",)),
        }
    )
    api.sync_media_state = AsyncMock()
    api.start_http2_processing = AsyncMock()
    api.stop_http2_processing = AsyncMock()
    return api


@pytest.fixture
async def provider(skill_api: FakeSkillApi) -> Any:
    """Return a provider with stored setup data and a mocked MA instance."""
    setup_data = {
        CONF_USERNAME: "user@example.com",
        CONF_LOGIN_DATA: meteorjson.dumps(LOGIN_DATA).decode(),
        CONF_API_URL: skill_api.url,
    }
    mass = MagicMock()
    mass.http_session = skill_api.session
    mass.storage_path = "/tmp/ma"  # noqa: S108 - never written to, the library is mocked
    mass.config.get.return_value = setup_data
    mass.config.decrypt_string.side_effect = lambda value: value
    mass.config.get_base_player_config.return_value = create_mock_config("Echo")
    # the players controller, holding what the provider registers
    protocols: dict[str, AlexaDevicesPlayer] = {}

    async def _register(player: AlexaDevicesPlayer) -> None:
        protocols[player.protocol_id] = player

    mass.players.register = AsyncMock(side_effect=_register)
    mass.players.wants_protocol.return_value = True
    mass.players.get_protocol.side_effect = protocols.get
    mass.players.iter_protocols.side_effect = lambda _instance_id: iter(protocols.values())

    def _create_task(coro: Coroutine[Any, Any, Any], **_kwargs: Any) -> MagicMock:
        # the device refresh loop is not run in these tests
        coro.close()
        return MagicMock()

    mass.create_task.side_effect = _create_task
    config = MagicMock()
    config.get_value.return_value = None
    alexa = AlexaDevicesProvider(mass, MagicMock(domain="alexa_devices"), config)
    yield alexa
    if hasattr(alexa, "api"):
        await alexa.unload()


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        pytest.param(CannotAuthenticate("expired"), LoginFailed, id="auth"),
        pytest.param(CannotConnect("offline"), ProviderUnavailableError, id="connect"),
        pytest.param(CannotRetrieveData("bad"), ProviderUnavailableError, id="data"),
        pytest.param(NoOnlineDevicesError(2), ProviderUnavailableError, id="no_devices"),
    ],
)
async def test_load_errors(
    provider: AlexaDevicesProvider,
    amazon_api: MagicMock,
    error: Exception,
    expected: type[MusicAssistantError],
) -> None:
    """A login error asks for a new sign-in, other errors let MA retry later."""
    amazon_api.login.login_mode_stored_data.side_effect = error

    with pytest.raises(expected):
        await provider.handle_async_init()


@pytest.mark.usefixtures("amazon_api")
async def test_load_uses_stored_login(
    provider: AlexaDevicesProvider, amazon_api_class: MagicMock
) -> None:
    """The stored login data is handed to the library, no password is needed."""
    await provider.handle_async_init()

    assert amazon_api_class.call_args.kwargs["login_data"] == LOGIN_DATA
    assert amazon_api_class.call_args.args[1:] == ("user@example.com", "")


@pytest.mark.usefixtures("amazon_api")
async def test_only_skill_capable_devices_become_players(provider: AlexaDevicesProvider) -> None:
    """Devices without voice control or the music skill capability are skipped."""
    await provider.handle_async_init()
    await provider.loaded_in_mass()
    await provider.discover_players()
    # a second discovery leaves the registered player alone
    await provider.discover_players()

    registered = [
        call.args[0].protocol_id
        for call in provider.mass.players.register.await_args_list  # type: ignore[attr-defined]
    ]
    assert registered == [SERIAL]


async def test_discover_group_with_online_member(
    provider: AlexaDevicesProvider, amazon_api: MagicMock
) -> None:
    """Register a WHA group and refresh its availability from its members."""
    devices = amazon_api.get_devices_data.return_value
    group = replace(
        devices[GROUP_SERIAL],
        device_family="WHA",
        device_cluster_members={GROUP_SERIAL: None, SERIAL: None, "UNKNOWN": None},
        online=False,
    )
    devices[GROUP_SERIAL] = group
    await provider.handle_async_init()
    await provider.discover_players()

    player = provider.get_protocol(GROUP_SERIAL)
    assert isinstance(player, AlexaDevicesPlayer)
    assert player.available is True

    devices[SERIAL] = replace(devices[SERIAL], online=False)
    player.update_device(group)
    assert player.available is False


async def test_pushed_volume_reaches_player(
    provider: AlexaDevicesProvider, amazon_api: MagicMock
) -> None:
    """Volume states pushed by Amazon update the matching player."""
    await provider.handle_async_init()
    await provider.loaded_in_mass()
    await provider.discover_players()
    player: AlexaDevicesPlayer = provider.mass.players.register.await_args.args[0]  # type: ignore[attr-defined]
    on_volume_state = amazon_api.on_volume_state_event.append.call_args.args[0]

    with patch.object(player, "update_state"):
        await on_volume_state(
            {
                SERIAL: AmazonVolumeState(volume=20, is_muted=False),
                "UNKNOWN": AmazonVolumeState(volume=90, is_muted=False),
            }
        )

    assert player.volume_level == 20


async def test_push_channel_reauth_unloads_with_login_error(
    provider: AlexaDevicesProvider, amazon_api: MagicMock
) -> None:
    """When the push channel needs a new login, the provider unloads with a login error."""
    await provider.handle_async_init()
    await provider.loaded_in_mass()
    on_reauth_required = amazon_api.start_http2_processing.call_args.kwargs["on_reauth_required"]

    await on_reauth_required()

    error = provider.mass.call_later.call_args.args[-1]  # type: ignore[attr-defined]
    assert isinstance(error, LoginFailed)


async def test_initial_state_reaches_registered_players(
    provider: AlexaDevicesProvider, amazon_api: MagicMock
) -> None:
    """The initial sync runs once the players exist, so they get the current state."""
    await provider.handle_async_init()
    on_volume_state = amazon_api.on_volume_state_event.append.call_args.args[0]

    async def _sync() -> None:
        await on_volume_state({SERIAL: AmazonVolumeState(volume=35, is_muted=False)})

    amazon_api.sync_media_state.side_effect = _sync
    await provider.loaded_in_mass()
    amazon_api.sync_media_state.assert_not_awaited()

    with patch.object(AlexaDevicesPlayer, "update_state"):
        await provider.discover_players()

    player: AlexaDevicesPlayer = provider.mass.players.register.await_args.args[0]  # type: ignore[attr-defined]
    assert player.volume_level == 35


async def test_failed_initial_sync_is_retried(
    provider: AlexaDevicesProvider, amazon_api: MagicMock
) -> None:
    """A sync that fails is tried again on the next discovery, until it succeeds once."""
    amazon_api.sync_media_state.side_effect = [CannotConnect("offline"), None]
    await provider.handle_async_init()
    await provider.loaded_in_mass()

    await provider.discover_players()
    await provider.discover_players()
    await provider.discover_players()

    assert amazon_api.sync_media_state.await_count == 2


async def test_initial_sync_login_error_unloads(
    provider: AlexaDevicesProvider, amazon_api: MagicMock
) -> None:
    """An expired login in the initial sync unloads with a login error, pushes still start."""
    amazon_api.sync_media_state.side_effect = CannotAuthenticate("expired")
    await provider.handle_async_init()
    await provider.loaded_in_mass()

    await provider.discover_players()

    amazon_api.start_http2_processing.assert_awaited_once()
    error = provider.mass.call_later.call_args.args[-1]  # type: ignore[attr-defined]
    assert isinstance(error, LoginFailed)


async def test_player_registered_after_sync_gets_state(
    provider: AlexaDevicesProvider, amazon_api: MagicMock
) -> None:
    """A player registered after the initial sync is synced too, unchanged passes are not."""
    await provider.handle_async_init()
    await provider.loaded_in_mass()
    provider.mass.players.wants_protocol.return_value = False  # type: ignore[attr-defined]
    await provider.discover_players()

    provider.mass.players.wants_protocol.return_value = True  # type: ignore[attr-defined]
    await provider.discover_players()
    await provider.discover_players()

    assert amazon_api.sync_media_state.await_count == 2
