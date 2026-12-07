"""The environment the MCP gives every Nsight process it starts."""

import os
import sys

from nsight_graphics_mcp import cli


def test_nsight_env_quiets_the_graphics_capture_notice():
    env = cli.nsight_env()
    assert env["NSIGHT_SUGGEST_GRAPHICS_CAPTURE"] == "0"
    assert env["PATH"] == os.environ["PATH"]


def test_caller_env_overrides_the_quieting_variable():
    env = cli.nsight_env({"NSIGHT_SUGGEST_GRAPHICS_CAPTURE": "1", "EXTRA": "x"})
    assert env["NSIGHT_SUGGEST_GRAPHICS_CAPTURE"] == "1"
    assert env["EXTRA"] == "x"


def test_run_passes_the_quieting_variable_to_the_child():
    probe = "import os; print(os.environ.get('NSIGHT_SUGGEST_GRAPHICS_CAPTURE'))"
    result = cli.run([sys.executable, "-c", probe], tool="python", timeout=60)
    assert result.ok
    assert result.stdout.strip() == "0"
