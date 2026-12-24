import os
import subprocess
import sys

import pytest


@pytest.mark.e2e
def test_zero_key_offline_package_execution() -> None:
    env = {key: value for key, value in os.environ.items() if key != "GEMINI_API_KEY"}
    code = (
        "import importlib.metadata, tiergate; "
        "assert tiergate.__version__ == importlib.metadata.version('tiergate'); "
        "print(tiergate.__version__)"
    )

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0.1.0.dev0"
