import os
import socket

import pytest

import tiergate


def test_package_exports_version() -> None:
    assert tiergate.__version__ == "0.1.0.dev0"


def test_offline_guard_blocks_create_connection() -> None:
    with pytest.raises(RuntimeError, match="offline"):
        socket.create_connection(("127.0.0.1", 80), timeout=0.1)


def test_offline_guard_blocks_socket_connect() -> None:
    with socket.socket() as sock, pytest.raises(RuntimeError, match="offline"):
        sock.connect(("127.0.0.1", 80))


def test_offline_guard_strips_gemini_api_key() -> None:
    assert "GEMINI_API_KEY" not in os.environ
