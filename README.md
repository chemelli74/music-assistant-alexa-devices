# Alexa Devices for Music Assistant

A [Music Assistant](https://music-assistant.io) player provider that streams to Amazon Alexa (Echo)
devices. It talks to Amazon with [aioamazondevices](https://github.com/chemelli74/aioamazondevices),
the library behind the Home Assistant Alexa Devices integration.

It is a community provider: an administrator of a Music Assistant server installs it from the
Marketplace in the app. It is experimental.

## What it needs

- **An Amazon account with two-step verification through an authenticator app.** The setup asks
  for a one-time code from that app. Only the e-mail address and the login session are stored; the
  password is not.
- **The Music Assistant companion skill and its API.** Amazon has no way to tell an Echo to play
  an address, so the provider hands each stream to the companion skill, and then opens the skill on
  the Echo with a voice command. The skill and its API are the same ones the Alexa provider of the
  server uses; its [documentation](https://www.music-assistant.io/player-support/alexa/) explains
  how to set them up.

## Setup

1. Install **Alexa Devices** from the Marketplace and add it under Settings > Players.
2. Enter your Amazon e-mail address, password and the current code from your authenticator app.
3. Enter the address of the companion skill API (default `http://localhost:5000`) and, when it is
   protected, its username and password.
4. Pick the language of the voice command that opens the skill on your devices.
5. If your skill's invocation name is not `music assistant`, enter its skill ID
   (`amzn1.ask.skill...`, shown in the Alexa developer console). The skill is then opened by ID.

Every Echo that can run the skill becomes a player. Speaker groups are left out, because Amazon
sends a voice command to each member on its own.

## What it does

- Plays Music Assistant streams through the companion skill, and keeps the skill's screen up to
  date with the playing track.
- Stops playback with Amazon's own media control; pauses and resumes through the skill.
- Sets the volume, and shows the volume and playback state that Amazon pushes, including changes
  made by voice or in the Alexa app.

## Support

Report problems in the [issues](https://github.com/chemelli74/music-assistant-alexa-devices/issues)
of this repository, with the log of Music Assistant.

## Development

The repository follows the
[community provider template](https://github.com/music-assistant/community-provider-template):
`uv sync`, then `uv run pytest`, `uv run ruff check .`, `uv run ruff format .`, `uv run mypy` and
`uv run codespell`. `scripts/run.sh` starts a Music Assistant server with this provider.

## Licence

Apache-2.0.
