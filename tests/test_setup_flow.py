"""Tests for the Alexa Devices setup flow."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any
from unittest import mock

import meteorjson
import pytest
from aioamazondevices.exceptions import CannotAuthenticate, CannotConnect, CannotRetrieveData
from music_assistant_models.enums import FlowStepType

from alexa_devices import setup_flow
from alexa_devices.constants import (
    CONF_API_BASIC_AUTH_PASSWORD,
    CONF_API_BASIC_AUTH_USERNAME,
    CONF_API_URL,
    CONF_LOGIN_DATA,
    CONF_OTP_CODE,
)
from music_assistant.constants import CONF_PASSWORD, CONF_USERNAME
from music_assistant.models.setup_flow import SetupFlowContext, SetupFlowError, SetupSession

if TYPE_CHECKING:
    from music_assistant_models.config_entries import ConfigValueType

LOGIN_DATA = {"site": "https://www.amazon.it", "customer_info": {"user_id": "AMZN1"}}
# login data of an earlier interactive login: it holds the device Amazon registered
STORED_LOGIN_DATA = {**LOGIN_DATA, "device_info": {"device_serial_number": "SERIAL1"}}
REFRESHED_LOGIN_DATA = {**STORED_LOGIN_DATA, "access_token": "fresh"}
SET_UP: dict[str, Any] = {
    CONF_USERNAME: "user@example.com",
    CONF_LOGIN_DATA: meteorjson.dumps(STORED_LOGIN_DATA).decode(),
    CONF_API_URL: "http://skill:5000",
    CONF_API_BASIC_AUTH_USERNAME: "skill_user",
    CONF_API_BASIC_AUTH_PASSWORD: "skill_pass",
}
KEEP_LOGIN: dict[str, ConfigValueType] = {
    CONF_USERNAME: "user@example.com",
    CONF_PASSWORD: None,
    CONF_OTP_CODE: None,
    CONF_API_URL: "http://new-skill:5000",
    CONF_API_BASIC_AUTH_USERNAME: "skill_user",
    CONF_API_BASIC_AUTH_PASSWORD: None,
}
CREDENTIALS: dict[str, ConfigValueType] = {
    CONF_USERNAME: "user@example.com",
    CONF_PASSWORD: "secret",
    CONF_OTP_CODE: "123456",
    CONF_API_URL: "http://skill:5000",
    CONF_API_BASIC_AUTH_USERNAME: "skill_user",
    CONF_API_BASIC_AUTH_PASSWORD: "skill_pass",
}


@pytest.fixture
def amazon_api() -> Iterator[mock.MagicMock]:
    """Mock the aioamazondevices API class."""
    with mock.patch("alexa_devices.provider.AmazonEchoApi", autospec=True) as api_class:
        api_class.return_value.login.login_mode_interactive = mock.AsyncMock(
            return_value=LOGIN_DATA
        )
        api_class.return_value.login.login_mode_stored_data = mock.AsyncMock(
            return_value=REFRESHED_LOGIN_DATA
        )
        yield api_class


def _make_session(
    collected: dict[str, Any],
    setup_data: dict[str, Any] | None = None,
    finish_errors: list[SetupFlowError] | None = None,
) -> SetupSession:
    """Build a real SetupSession that records the finished values."""

    async def finish(_session: SetupSession, values: dict[str, Any]) -> dict[str, str]:
        if finish_errors:
            raise finish_errors.pop(0)
        collected.update(values)
        return {"instance_id": "alexa_devices--1"}

    mass = mock.Mock()
    mass.storage_path = "/tmp/ma"  # noqa: S108 - never written to, the library is mocked
    context = SetupFlowContext(
        kind="setup", reason="user", domain="alexa_devices", setup_data=setup_data or {}
    )
    return SetupSession(mass, "flow-test", context, finish)


async def _wait_for(predicate: Callable[[], Any], timeout: float = 5.0) -> Any:
    """Wait until the predicate returns truthy (or fail the test)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := predicate():
            return result
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met within timeout")


async def _wait_form(session: SetupSession, errors: dict[str, str] | None = None) -> None:
    """Wait until the credentials form is presented (with the given errors)."""
    await _wait_for(
        lambda: (
            session.current_step
            and session.current_step.type == FlowStepType.FORM
            and session.current_step.step_id == "credentials"
            and session.current_step.errors == (errors or {})
        )
    )


async def test_login_stores_login_data_not_password(amazon_api: mock.MagicMock) -> None:
    """A successful login stores the login data, never the password or one-time code."""
    collected: dict[str, Any] = {}
    session = _make_session(collected)
    task = asyncio.create_task(setup_flow.run_setup(session))
    await _wait_form(session)

    session.handle_submit(CREDENTIALS)
    await _wait_for(lambda: session.finished)
    await task

    amazon_api.return_value.login.login_mode_interactive.assert_awaited_once_with("123456")
    assert collected == {
        CONF_USERNAME: "user@example.com",
        CONF_LOGIN_DATA: meteorjson.dumps(LOGIN_DATA).decode(),
        CONF_API_URL: "http://skill:5000",
        CONF_API_BASIC_AUTH_USERNAME: "skill_user",
        CONF_API_BASIC_AUTH_PASSWORD: "skill_pass",
    }


@pytest.mark.parametrize(
    ("error", "error_key"),
    [
        pytest.param(CannotAuthenticate("wrong otp"), "invalid_auth", id="invalid_auth"),
        pytest.param(CannotConnect("offline"), "cannot_connect", id="cannot_connect"),
        pytest.param(CannotRetrieveData("bad json"), "cannot_retrieve_data", id="bad_data"),
    ],
)
async def test_login_error_shows_form_again(
    amazon_api: mock.MagicMock, error: Exception, error_key: str
) -> None:
    """A failed login shows the form again with the error, a retry can still succeed."""
    amazon_api.return_value.login.login_mode_interactive.side_effect = [error, LOGIN_DATA]
    collected: dict[str, Any] = {}
    session = _make_session(collected)
    task = asyncio.create_task(setup_flow.run_setup(session))
    await _wait_form(session)

    session.handle_submit(CREDENTIALS)
    await _wait_form(session, {"base": error_key})
    session.handle_submit(CREDENTIALS)
    await _wait_for(lambda: session.finished)
    await task

    assert collected[CONF_LOGIN_DATA] == meteorjson.dumps(LOGIN_DATA).decode()


@pytest.mark.usefixtures("amazon_api")
async def test_sign_in_again_keeps_skill_api_password() -> None:
    """Signing in again prefills the form and keeps the skill API password if left empty."""
    collected: dict[str, Any] = {}
    session = _make_session(
        collected,
        setup_data={
            CONF_USERNAME: "user@example.com",
            CONF_LOGIN_DATA: "{}",
            CONF_API_URL: "http://skill:5000",
            CONF_API_BASIC_AUTH_USERNAME: "skill_user",
            CONF_API_BASIC_AUTH_PASSWORD: "skill_pass",
        },
    )
    task = asyncio.create_task(setup_flow.run_setup(session))
    await _wait_form(session)
    assert session.current_step is not None
    prefilled = {entry.key: entry.value for entry in session.current_step.entries}
    assert prefilled[CONF_USERNAME] == "user@example.com"
    assert prefilled[CONF_API_BASIC_AUTH_PASSWORD] is None

    session.handle_submit({**CREDENTIALS, CONF_API_BASIC_AUTH_PASSWORD: None})
    await _wait_for(lambda: session.finished)
    await task

    assert collected[CONF_API_BASIC_AUTH_PASSWORD] == "skill_pass"
    assert collected[CONF_LOGIN_DATA] == meteorjson.dumps(LOGIN_DATA).decode()


def _required(session: SetupSession) -> dict[str, bool]:
    """Return which credential fields the presented form requires."""
    assert session.current_step is not None
    return {
        entry.key: entry.required
        for entry in session.current_step.entries
        if entry.key in (CONF_PASSWORD, CONF_OTP_CODE)
    }


async def test_configure_again_keeps_stored_login(amazon_api: mock.MagicMock) -> None:
    """Configuring again without password and code keeps the stored login: no new device."""
    collected: dict[str, Any] = {}
    session = _make_session(collected, setup_data=SET_UP)
    task = asyncio.create_task(setup_flow.run_setup(session))
    await _wait_form(session)
    assert _required(session) == {CONF_PASSWORD: False, CONF_OTP_CODE: False}

    session.handle_submit(KEEP_LOGIN)
    await _wait_for(lambda: session.finished)
    await task

    login = amazon_api.return_value.login
    login.login_mode_stored_data.assert_awaited_once_with()
    login.login_mode_interactive.assert_not_awaited()
    # the client was built with the stored login data, so it reuses its registered device
    assert amazon_api.call_args.kwargs["login_data"] == STORED_LOGIN_DATA
    assert collected == {
        CONF_USERNAME: "user@example.com",
        CONF_LOGIN_DATA: meteorjson.dumps(REFRESHED_LOGIN_DATA).decode(),
        CONF_API_URL: "http://new-skill:5000",
        CONF_API_BASIC_AUTH_USERNAME: "skill_user",
        CONF_API_BASIC_AUTH_PASSWORD: "skill_pass",
    }


async def test_expired_stored_login_asks_to_sign_in(amazon_api: mock.MagicMock) -> None:
    """A stored login Amazon rejects makes password and code required for a new sign-in."""
    login = amazon_api.return_value.login
    login.login_mode_stored_data.side_effect = CannotAuthenticate("expired")
    collected: dict[str, Any] = {}
    session = _make_session(collected, setup_data=SET_UP)
    task = asyncio.create_task(setup_flow.run_setup(session))
    await _wait_form(session)

    session.handle_submit(KEEP_LOGIN)
    await _wait_form(session, {"base": "login_expired"})
    assert _required(session) == {CONF_PASSWORD: True, CONF_OTP_CODE: True}

    # the form itself now refuses empty password and code
    session.handle_submit(KEEP_LOGIN)
    await _wait_form(session, {CONF_PASSWORD: "required", CONF_OTP_CODE: "required"})
    session.handle_submit(CREDENTIALS)
    await _wait_for(lambda: session.finished)
    await task

    login.login_mode_stored_data.assert_awaited_once_with()
    login.login_mode_interactive.assert_awaited_once_with("123456")
    assert collected[CONF_LOGIN_DATA] == meteorjson.dumps(LOGIN_DATA).decode()


async def test_entered_credentials_sign_in_again(amazon_api: mock.MagicMock) -> None:
    """Filling in password and code is a deliberate new sign-in, even with a stored login."""
    collected: dict[str, Any] = {}
    session = _make_session(collected, setup_data=SET_UP)
    task = asyncio.create_task(setup_flow.run_setup(session))
    await _wait_form(session)

    session.handle_submit(CREDENTIALS)
    await _wait_for(lambda: session.finished)
    await task

    amazon_api.return_value.login.login_mode_stored_data.assert_not_awaited()
    amazon_api.return_value.login.login_mode_interactive.assert_awaited_once_with("123456")
    assert collected[CONF_LOGIN_DATA] == meteorjson.dumps(LOGIN_DATA).decode()


FIELDS_REQUIRED = {CONF_PASSWORD: "required", CONF_OTP_CODE: "required"}


@pytest.mark.parametrize(
    ("setup_data", "submitted", "errors"),
    [
        # the stored login belongs to the old account: signing in to another needs both
        pytest.param(
            SET_UP,
            {**KEEP_LOGIN, CONF_USERNAME: "other@example.com"},
            {"base": "login_required"},
            id="other_account",
        ),
        pytest.param(
            SET_UP,
            {**KEEP_LOGIN, CONF_PASSWORD: "secret"},
            {"base": "login_required"},
            id="no_code",
        ),
        # no stored login: the form itself requires both fields
        pytest.param(None, KEEP_LOGIN, FIELDS_REQUIRED, id="first_setup"),
        pytest.param(
            {**SET_UP, CONF_LOGIN_DATA: "{}"}, KEEP_LOGIN, FIELDS_REQUIRED, id="no_device_in_login"
        ),
    ],
)
async def test_sign_in_needs_password_and_code(
    amazon_api: mock.MagicMock,
    setup_data: dict[str, Any] | None,
    submitted: dict[str, ConfigValueType],
    errors: dict[str, str],
) -> None:
    """Without a usable stored login for the account, both password and code are needed."""
    session = _make_session({}, setup_data=setup_data)
    task = asyncio.create_task(setup_flow.run_setup(session))
    await _wait_form(session)

    session.handle_submit(submitted)
    await _wait_form(session, errors)

    amazon_api.return_value.login.login_mode_stored_data.assert_not_awaited()
    amazon_api.return_value.login.login_mode_interactive.assert_not_awaited()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


async def test_retry_after_failed_finish_reuses_new_login(amazon_api: mock.MagicMock) -> None:
    """When applying the values fails, the retry keeps the login just made: one device."""
    amazon_api.return_value.login.login_mode_interactive.return_value = STORED_LOGIN_DATA
    error = SetupFlowError("provider failed to load")
    collected: dict[str, Any] = {}
    session = _make_session(collected, finish_errors=[error])
    task = asyncio.create_task(setup_flow.run_setup(session))
    await _wait_form(session)

    session.handle_submit(CREDENTIALS)
    await _wait_form(session, {"base": str(error)})
    assert _required(session) == {CONF_PASSWORD: False, CONF_OTP_CODE: False}
    session.handle_submit(KEEP_LOGIN)
    await _wait_for(lambda: session.finished)
    await task

    login = amazon_api.return_value.login
    login.login_mode_interactive.assert_awaited_once_with("123456")
    login.login_mode_stored_data.assert_awaited_once_with()
