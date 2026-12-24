import socket
from typing import NoReturn

import pytest

_OFFLINE_ERROR = (
    "Outbound network access is blocked in offline tests (ADR-0002). "
    "Mark the test with @pytest.mark.live_record to allow live calls."
)


def _block_network(*_args: object, **_kwargs: object) -> NoReturn:
    raise RuntimeError(_OFFLINE_ERROR)


@pytest.fixture(autouse=True)
def _enforce_offline_guard(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if request.node.get_closest_marker("live_record") is not None:
        return

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(socket.socket, "connect", _block_network)
    monkeypatch.setattr(socket.socket, "connect_ex", _block_network)
    monkeypatch.setattr(socket, "create_connection", _block_network)
