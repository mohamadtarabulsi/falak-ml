# SPDX-License-Identifier: SUL-1.0
"""Build the extension file for Claude Desktop, then start it as a check.

Run it from a checkout with `python -m pip install '.[assistant]'`. It needs
uv, Node.js and network access.
"""

import argparse
import hashlib
import io
import json
import os
import pathlib
import shutil
import subprocess
import tarfile
import tempfile
import zipfile

import anyio
import mcp

from falak_ml.assistant import access
from falak_ml.assistant import server

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_PACKER = "@anthropic-ai/mcpb@2.1.2"


def _run(command: str, *paths: os.PathLike, folder: pathlib.Path) -> None:
    subprocess.run([*command.split(), *paths], cwd=folder, check=True)


def _source(folder: pathlib.Path) -> pathlib.Path:
    """Copies the last commit, so that no other file gets into the bundle."""
    tree = subprocess.check_output(["git", "archive", "HEAD"], cwd=_ROOT)
    with tarfile.open(fileobj=io.BytesIO(tree)) as archive:
        archive.extractall(folder, filter="data")
    return folder


def _add_package(bundle: pathlib.Path, wheel: pathlib.Path) -> None:
    """Puts Falak in the bundle and locks the packages that it needs."""
    (bundle / "wheels").mkdir()
    shutil.copy(wheel, bundle / "wheels")
    package = pathlib.Path("wheels", wheel.name)
    _run("uv add --quiet --no-sync --extra=assistant", package, folder=bundle)


def _complete(manifest: pathlib.Path, version: str) -> None:
    """Writes the version and the tools into the manifest."""
    allowed = access.Access([manifest.parent])
    tools = anyio.run(server.create_server(allowed, None).list_tools)
    content = json.loads(manifest.read_text(encoding="utf-8"))
    content["version"] = version
    content["tools"] = [
        {"name": tool.name, "description": tool.description.partition("\n")[0]}
        for tool in tools
    ]
    text = json.dumps(content, indent=2) + "\n"
    manifest.write_text(text, encoding="utf-8")


async def _start(command: str, arguments: list[str]) -> list[str]:
    """Starts the server and returns the names of its tools."""
    options = mcp.StdioServerParameters(command=command, args=arguments)
    async with mcp.Client(options) as client:
        return [tool.name for tool in (await client.list_tools()).tools]


def _check(package: pathlib.Path, workspace: pathlib.Path) -> None:
    """Installs and starts the file the way that Claude Desktop does."""
    place = workspace / "Claude Extensions"
    with zipfile.ZipFile(package) as archive:
        archive.extractall(place)
    tables = workspace / "My tables"
    tables.mkdir()
    _run("uv sync --quiet", folder=place)
    manifest = json.loads((place / "manifest.json").read_text("utf-8"))
    start = manifest["server"]["mcp_config"]
    values = {"${__dirname}": str(place), "${user_config.folders}": str(tables)}
    arguments = [values.get(value, value) for value in start["args"]]
    found = anyio.run(_start, start["command"], arguments)
    expected = [tool["name"] for tool in manifest["tools"]]
    if found != expected:
        raise SystemExit(f"The server offers {found}, not {expected}")


def main() -> None:
    """Writes dist/falak-ml-<version>.mcpb if it starts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "wheel",
        nargs="?",
        type=pathlib.Path,
        help="Wheel to ship, by default a new one of the last commit",
    )
    wheel = parser.parse_args().wheel
    with tempfile.TemporaryDirectory() as temporary:
        workspace = pathlib.Path(temporary)
        source = _source(workspace / "source")
        if wheel is None:
            _run("uv build --quiet --wheel --out-dir", workspace, folder=source)
            (wheel,) = workspace.glob("*.whl")
        bundle = workspace / "bundle"
        shutil.copytree(source / "assistant" / "desktop", bundle)
        shutil.copy(source / "LICENSE", bundle)
        _add_package(bundle, wheel)
        version = wheel.name.split("-")[1]
        _complete(bundle / "manifest.json", version)
        package = workspace / f"falak-ml-{version}.mcpb"
        _run(f"npx --yes {_PACKER} pack", bundle, package, folder=workspace)
        _check(package, workspace)
        (_ROOT / "dist").mkdir(exist_ok=True)
        shutil.copy(package, _ROOT / "dist")
        digest = hashlib.sha256(package.read_bytes()).hexdigest()
    print(f"{digest}  dist/{package.name}")


if __name__ == "__main__":
    main()
