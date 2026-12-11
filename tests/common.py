"""Test doubles of the server's own test helpers, which the server package does not ship."""

import logging
from unittest.mock import MagicMock


def create_mock_config(name: str) -> MagicMock:
    """Create a mock player config with the given name."""
    config = MagicMock()
    config.name = None
    config.default_name = name
    config.get_value = MagicMock(return_value="none")
    return config


class MockProvider:
    """Mock player provider for testing."""

    def __init__(
        self, domain: str, instance_id: str = "test_instance", mass: MagicMock | None = None
    ) -> None:
        """Initialize the mock provider."""
        self.domain = domain
        self.instance_id = instance_id
        self.name = f"Mock {domain.title()}"
        self.manifest = MagicMock()
        self.manifest.name = f"Mock {domain} Provider"
        self.mass = mass or MagicMock()
        self.dashboards = MagicMock()
        self.logger = logging.getLogger(f"test.{domain}")
        self.unloading = False
        self.players: list[object] = []
