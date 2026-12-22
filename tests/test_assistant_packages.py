# SPDX-License-Identifier: SUL-1.0
"""Checks the files that install Falak in Claude, and the guide."""

import json
import os
import pathlib
import re
import subprocess
import sys
import tomllib

import pytest

mcp = pytest.importorskip("mcp")
anyio = pytest.importorskip("anyio")

# pylint: disable=wrong-import-position
from falak_ml import _arguments
from falak_ml.assistant import _runs
from falak_ml.assistant import access
from falak_ml.assistant import server

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_DESKTOP = _ROOT / "assistant" / "desktop"
_PLUGIN = _ROOT / "assistant" / "plugin"


def _read(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(name="tools")
def _tools(tmp_path) -> set[str]:
    offered = server.create_server(access.Access([tmp_path]), _runs.Runs())
    return {tool.name for tool in anyio.run(offered.list_tools)}


def _start(*folders) -> list[str]:
    """Fills in the command of the extension as Claude Desktop does."""
    start = _read(_DESKTOP / "manifest.json")["server"]["mcp_config"]
    assert start["command"] == "uv"
    values = {"${__dirname}": [_DESKTOP], "${user_config.folders}": folders}
    command = []
    for part in start["args"]:
        command.extend(map(str, values.get(part, [part])))
    assert command[:4] == ["run", "--directory", str(_DESKTOP), "--frozen"]
    assert command[4:6] == ["--no-dev", "server.py"]
    return [str(_DESKTOP / "server.py"), *command[6:]]


def test_the_extension_starts_with_the_chosen_folders(tmp_path, tools):
    folders = [tmp_path / "My tables", tmp_path / "more"]
    for folder in folders:
        folder.mkdir()
        (folder / f"{folder.name}.csv").write_text("a,b\n1,2\n")
    options = mcp.StdioServerParameters(
        command=sys.executable, args=_start(*folders), env=dict(os.environ)
    )

    async def talk():
        async with mcp.Client(options) as client:
            offered = (await client.list_tools()).tools
            return {tool.name for tool in offered}, await client.call_tool(
                "list_files", {}
            )

    offered, answer = anyio.run(talk)
    assert offered == tools
    listed = json.dumps(answer.structured_content)
    assert "My tables.csv" in listed and "more.csv" in listed


def test_the_extension_names_a_folder_that_is_gone(tmp_path):
    gone = tmp_path / "gone"
    result = subprocess.run(
        [sys.executable, *_start(gone)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1 and not result.stdout
    assert result.stderr.strip() == f"{gone} is not a folder"


def test_the_plugin_starts_a_command_that_exists():
    (market,) = _read(_ROOT / ".claude-plugin" / "marketplace.json")["plugins"]
    assert (_ROOT / market["source"]).resolve() == _PLUGIN
    plugin = _read(_PLUGIN / ".claude-plugin" / "plugin.json")
    assert plugin["name"] == market["name"]
    start = _read(_PLUGIN / ".mcp.json")["mcpServers"]["falak-ml"]
    place = start["args"].index("--from") + 1
    extra = re.match(r"falak-ml\[([\w-]+)\]", start["args"][place])[1]
    with (_ROOT / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)["project"]
    assert extra in project["optional-dependencies"]
    program, *arguments = start["args"][place + 1 :]
    assert start["command"] == "uvx" and program in project["scripts"]
    args = _arguments.build_parser("").parse_args(arguments)
    assert args.command == "serve"
    assert args.folder == ["${CLAUDE_PROJECT_DIR}"]
    assert not args.allow_web and args.http is None


def test_the_skill_and_the_guide_name_real_tools(tools):
    skill = _PLUGIN / "skills" / "forecast-and-predict" / "SKILL.md"
    text = skill.read_text(encoding="utf-8")
    assert f"name: {skill.parent.name}\n" in text
    guide = (_ROOT / "docs" / "assistant.md").read_text(encoding="utf-8")
    assert tools <= set(re.findall(r"`(\w+)`", guide))
    options = {"quality", "changes", "ignore"}
    words = {"running", "fast", "balanced", "best", "not_shown", "from_file"}
    words |= {"forecast_by_series", "low", "high"}
    assert set(re.findall(r"`(\w+)`", text)) <= tools | options | words
