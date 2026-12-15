"""
Setup flow for the Alexa Devices player provider.

aioamazondevices logs in with the account e-mail, password and a one-time code from
the authenticator app set up for Amazon two-step verification; no proxied Amazon
login page is involved. Only the resulting login data (tokens and cookies) is stored,
not the password: a new sign-in asks for the password and a fresh code again.

Each interactive login registers a new virtual device on the Amazon account. So when the
provider is configured again with its stored login, password and code may be left empty:
the stored login is checked and kept, and Amazon sees no new device.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import aiohttp
import meteorjson
from aioamazondevices.exceptions import AmazonError, CannotAuthenticate, CannotConnect
from music_assistant_models.config_entries import ConfigEntry
from music_assistant_models.enums import ConfigEntryType

from music_assistant.constants import CONF_PASSWORD, CONF_USERNAME
from music_assistant.models.setup_flow import SetupFlowError, StepExpiredError

from .constants import (
    CONF_API_BASIC_AUTH_PASSWORD,
    CONF_API_BASIC_AUTH_USERNAME,
    CONF_API_URL,
    CONF_LOGIN_DATA,
    CONF_OTP_CODE,
    DEFAULT_API_URL,
)
from .provider import create_api

if TYPE_CHECKING:
    from music_assistant_models.config_entries import ConfigValueType

    from music_assistant.mass import MusicAssistant
    from music_assistant.models.setup_flow import SetupSession

LOGIN_TIMEOUT = 90


async def run_setup(session: SetupSession) -> None:
    """
    Run the Alexa Devices setup flow.

    :param session: The setup session driving the flow.
    """
    collected: dict[str, ConfigValueType] = dict(session.context.setup_data)
    stored_login = _stored_login_data(collected)
    errors: dict[str, str | SetupFlowError] | None = None
    while True:
        values = await session.form(
            _credential_entries(collected, can_keep_login=stored_login is not None),
            step_id="credentials",
            errors=errors,
            last_step=True,
        )
        username = str(values[CONF_USERNAME])
        password = values.get(CONF_PASSWORD)
        otp_code = values.get(CONF_OTP_CODE)
        keep_login = (
            stored_login is not None
            and not password
            and not otp_code
            and username == collected.get(CONF_USERNAME)
        )
        if not keep_login and not (password and otp_code):
            # no stored login for this account: an interactive login needs both
            errors = {"base": "login_required"}
            continue
        try:
            if keep_login:
                assert stored_login is not None
                login_data = await session.progress_until(
                    _check_stored_login(session.mass, username, stored_login),
                    step_id="check_login",
                    text="check_login",
                    expires_in=LOGIN_TIMEOUT,
                )
            else:
                login_data = await session.progress_until(
                    _login(session.mass, username, str(password), str(otp_code)),
                    step_id="login",
                    text="login",
                    expires_in=LOGIN_TIMEOUT,
                )
        except CannotAuthenticate:
            if keep_login:
                # the stored login no longer works: from now on sign in again
                stored_login = None
                errors = {"base": "login_expired"}
            else:
                errors = {"base": "invalid_auth"}
            continue
        except CannotConnect, StepExpiredError:
            errors = {"base": "cannot_connect"}
            continue
        except AmazonError:
            errors = {"base": "cannot_retrieve_data"}
            continue

        previous_api_password = collected.get(CONF_API_BASIC_AUTH_PASSWORD)
        stored_login = login_data
        collected = {
            CONF_USERNAME: username,
            CONF_LOGIN_DATA: meteorjson.dumps(login_data).decode(),
            CONF_API_URL: values[CONF_API_URL],
            CONF_API_BASIC_AUTH_USERNAME: values.get(CONF_API_BASIC_AUTH_USERNAME),
            # secure values are never prefilled: keep the stored one when left empty
            CONF_API_BASIC_AUTH_PASSWORD: values.get(CONF_API_BASIC_AUTH_PASSWORD)
            or previous_api_password,
        }
        try:
            await session.finish(collected)
        except SetupFlowError as err:
            errors = {"base": err}
        else:
            return


async def _login(
    mass: MusicAssistant, username: str, password: str, otp_code: str
) -> dict[str, Any]:
    """Log in to Amazon interactively and return the login data to store."""
    async with aiohttp.ClientSession() as http_session:
        api = create_api(http_session, username, password, mass.storage_path)
        return await api.login.login_mode_interactive(otp_code)


async def _check_stored_login(
    mass: MusicAssistant, username: str, login_data: dict[str, Any]
) -> dict[str, Any]:
    """Check the stored login still works and return its (refreshed) login data."""
    async with aiohttp.ClientSession() as http_session:
        # no password: a stored login never signs in interactively, so registers no device
        api = create_api(http_session, username, "", mass.storage_path, login_data)
        return await api.login.login_mode_stored_data()


def _stored_login_data(setup_data: dict[str, ConfigValueType]) -> dict[str, Any] | None:
    """Return the stored login data of an already set up provider, or None."""
    raw = setup_data.get(CONF_LOGIN_DATA)
    if not raw or not setup_data.get(CONF_USERNAME):
        return None
    try:
        login_data = meteorjson.loads(str(raw))
    except ValueError:
        return None
    # aioamazondevices needs the device it registered to log in with stored data
    if not isinstance(login_data, dict) or "device_info" not in login_data:
        return None
    return login_data


def _credential_entries(
    prefill: dict[str, ConfigValueType], *, can_keep_login: bool
) -> list[ConfigEntry]:
    """
    Return the credential form entries, prefilling the non-secret fields.

    :param prefill: Values to prefill (the provider's current setup data).
    :param can_keep_login: The stored login can be kept: password and code are optional.
    """
    return [
        ConfigEntry(
            key=CONF_USERNAME,
            type=ConfigEntryType.STRING,
            required=True,
            value=prefill.get(CONF_USERNAME),
        ),
        ConfigEntry(
            key=CONF_PASSWORD, type=ConfigEntryType.SECURE_STRING, required=not can_keep_login
        ),
        ConfigEntry(key=CONF_OTP_CODE, type=ConfigEntryType.STRING, required=not can_keep_login),
        ConfigEntry(
            key=CONF_API_URL,
            type=ConfigEntryType.STRING,
            required=True,
            default_value=DEFAULT_API_URL,
            value=prefill.get(CONF_API_URL),
        ),
        ConfigEntry(
            key=CONF_API_BASIC_AUTH_USERNAME,
            type=ConfigEntryType.STRING,
            required=False,
            value=prefill.get(CONF_API_BASIC_AUTH_USERNAME),
        ),
        ConfigEntry(
            key=CONF_API_BASIC_AUTH_PASSWORD, type=ConfigEntryType.SECURE_STRING, required=False
        ),
    ]
