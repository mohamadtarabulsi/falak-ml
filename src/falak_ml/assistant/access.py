# SPDX-License-Identifier: SUL-1.0
"""Decides which files a connected program may read and where it may write."""

from collections import abc
import contextlib
import difflib
import os
import pathlib
import re
from urllib import request

from falak_ml.assistant import _words

READABLE = (
    ".csv .tsv .json .jsonl .ndjson .xlsx .xlsm .parquet .pq .feather .arrow "
    ".ipc"
).split()
# Every readable file that a run writes. Trained models are never opened.
RESULTS = (
    "report.txt settings.json forecast.csv changes.csv predictions.csv "
    "leaderboard.csv importance.csv rows.csv by_item.csv by_month.csv "
    "by_ahead.csv forecasters.csv checks.csv columns.csv held_out.csv "
    "clean.csv to_look_at.csv unusual.csv series.csv times.csv members.csv "
    "differences.csv outliers.csv map.csv recommendations.csv choices.csv "
    "channels.csv suggested_split.csv by_date.csv weights.csv "
    "hidden_causes.csv who_ranked.csv who_leaderboard.csv risk_factors.csv "
    "calibration.csv still_running.csv dates.csv orders.csv orders.txt "
    "replay.csv strategies.csv days.csv chances.csv "
    "contracts.csv expiries.csv strikes.csv updates.csv signals.csv "
    "risk.csv prices.csv history.csv falls.csv levels.csv "
    "phases.csv pairs.csv likeness.csv together.csv decisions.csv answers.csv"
).split()
# Anybody can have a report.txt. Beside it, a run writes one of these.
_SIGNS = (
    "model.falak settings.json leaderboard.csv checks.csv clean.csv "
    "unusual.csv series.csv choices.csv dates.csv orders.csv strategies.csv "
    "chances.csv contracts.csv signals.csv risk.csv levels.csv "
    "pairs.csv answers.csv"
).split()
LONGEST_PATH = 4096
# Bytes that most systems allow in the name of a file or folder.
_LONGEST_NAME = 255
_LONGEST_STEM = 200
# Some programs hand over a dropped file in this form.
_DROPPED = re.compile(r"(?is)file:(?://(?:localhost)?)?(/(?!/).*)")
_ADDRESS = re.compile(r"[a-z][a-z0-9+.:-]*:/", re.IGNORECASE)


def suffix(name: str | os.PathLike) -> str:
    """Returns the ending that tells the format of a file, without .gz."""
    path = pathlib.PurePath(name)
    if path.suffix.lower() == ".gz":
        path = path.with_suffix("")
    return path.suffix.lower()


def closed(name: str | os.PathLike) -> ValueError:
    """Explains that the system does not let Falak open a file."""
    return ValueError(
        f"{name} can't be opened. Ask the user to close it in other programs, "
        "or to check who may read it and its folder"
    )


def _exists(path: pathlib.Path) -> bool:
    """Tells whether a path leads to something.

    Unlike the method of pathlib it is the same in every version of Python.

    Raises:
        PermissionError: If a folder on the way is closed.
    """
    try:
        path.stat()
    except PermissionError:
        raise
    except (OSError, ValueError):  # For example a name that is too long.
        return False
    return True


def is_result(folder: str | os.PathLike) -> bool:
    """Tells a folder that a run wrote from others that hold a report."""
    held = [
        os.path.isfile(os.path.join(folder, name))
        for name in ("report.txt", *_SIGNS)
    ]
    return held[0] and any(held[1:])


def _check(name: str) -> None:
    """Refuses text that can't be a path."""
    if "\0" in name or not name.strip():
        raise ValueError("Expected the path of a file or folder")
    if _ADDRESS.match(name) and not pathlib.PureWindowsPath(name).drive:
        raise ValueError(f"{name} is not a file on this computer")


def _is_web(name: str) -> bool:
    return name[:8].lower() == "https://"


def _typed(name: str) -> str:
    """Takes the path from an address such as file:///C:/Users/me/a.csv."""
    found = _DROPPED.fullmatch(name)
    return request.url2pathname(found[1]) if found else name


def _root(folder: str | os.PathLike) -> pathlib.Path:
    """Checks one allowed folder."""
    path = pathlib.Path(folder).expanduser().absolute()
    if not path.is_dir():
        raise ValueError(f"{folder} is not a folder")
    return path


def _meant(name: str, found: abc.Iterable[pathlib.Path]) -> str:
    """Asks about files or folders with almost the same name."""
    found = list(found)
    wanted = pathlib.PurePath(name).stem.casefold()
    stems = {path.stem.casefold() for path in found}
    alike = difflib.get_close_matches(wanted, stems)
    near = [str(path) for path in found if path.stem.casefold() in alike]
    names = " or ".join(near[:3])
    return f"Did you mean {names}? " if near else ""


class Access:
    """Folders that a connected program may use. Everything else is refused.

    Paths are followed to the real file first, so that neither .. nor a link
    leads out of the folders. Hidden files and folders are left alone.
    """

    def __init__(
        self,
        folders: abc.Iterable[str | os.PathLike] = (),
        *,
        web: bool = False,
    ):
        """Names the folders.

        Args:
            folders: Allowed folders with everything inside them. By default
                the current folder.
            web: Whether tables may also come from an https address.

        Raises:
            ValueError: If a folder does not exist, or if none is given and
                the current folder is the whole disk.
        """
        chosen = [_root(folder) for folder in folders]
        if not chosen:
            chosen = [pathlib.Path.cwd()]
            if chosen[0] == pathlib.Path(chosen[0].anchor):
                raise ValueError(
                    "Name the folder with your tables, as in --folder "
                    "Documents/sales. Without it the whole disk would be open"
                )
        self.folders = tuple(dict.fromkeys(chosen))
        self.web = web

    def _below(self, path: pathlib.Path) -> pathlib.Path | None:
        """Returns the path below the nearest allowed folder that holds it."""
        roots = {*self.folders, *(place.resolve() for place in self.folders)}
        # The user may name a folder in another one, even if it is hidden.
        for root in sorted(roots, key=lambda root: -len(root.parts)):
            if path.is_relative_to(root):
                return path.relative_to(root)
        return None

    def _holds(self, path: pathlib.Path) -> bool:
        return self._below(path) is not None

    def _refusal(self, path: str) -> ValueError:
        allowed = ", ".join(map(str, self.folders))
        return ValueError(
            f"{path} is outside the allowed folders: {allowed}. Ask the user "
            "to move the file there, or to allow its folder in the settings "
            "of Falak ML"
        )

    def _shown(self, path: pathlib.Path) -> pathlib.Path:
        """Finds a file by the way that an answer showed its path.

        Answers show a double space or a line break in a name as one space.
        """
        parts = self._below(path).parts
        found = path.parents[len(parts) - 1] if parts else path
        for part in parts:
            known = os.path.isdir(found) and self._holds(found.resolve())
            if known and not _exists(found / part):
                names = [n for n in os.listdir(found) if n[0] != "."]
                part = _words.match(part, names, LONGEST_PATH)
            found /= part
        return found

    def _options(self, name: str) -> list[pathlib.Path]:
        """Returns where a name can be, without a look at anything outside."""
        path = _typed(name)
        _check(path)
        given = pathlib.Path(path)
        # A file can be named ~backup.csv. Only ~/ and ~name/ are folders.
        if str(given) == "~" or len(given.parts) > 1:
            given = given.expanduser()
        options = [os.path.normpath(folder / given) for folder in self.folders]
        near = [
            path for path in map(pathlib.Path, options) if self._holds(path)
        ]
        if not near:
            raise self._refusal(name)
        return near

    def _near(self, name: str) -> pathlib.Path:
        """Finds a name in the folders, also if it was shown in another way.

        Raises:
            ValueError: If several folders hold the name. Never choose one of
                two tables in silence.
        """
        near = self._options(name)
        for paths in (near, map(self._shown, near)):
            found = {path.resolve(): path for path in paths if _exists(path)}
            # A dot has no name. It means the folders themselves.
            if len(found) > 1 and pathlib.PurePath(name).name:
                places = " and ".join(map(str, found.values()))
                raise ValueError(
                    f"{name} is in several folders: {places}. Pass the full "
                    "path. If it is not clear which one, ask the user"
                )
            if found:
                return next(iter(found.values()))
        return near[0]

    def _neighbors(self, name: str) -> abc.Iterator[pathlib.Path]:
        """Yields the visible files and folders where a name should be."""
        for place in dict.fromkeys(p.parent for p in self._options(name)):
            with contextlib.suppress(OSError):
                if self._holds(place.resolve()):
                    for path in place.iterdir():
                        if path.name[0] != "." and not path.is_symlink():
                            yield path

    def path(self, name: str) -> pathlib.Path:
        """Returns the real location of a path inside the allowed folders.

        Args:
            name: Full path, or one that starts in an allowed folder.

        Raises:
            ValueError: If the path leads anywhere else.
        """
        try:
            real = self._near(name).resolve()
        except PermissionError as error:
            raise closed(name) from error
        except (OSError, RuntimeError) as error:  # Links in a circle.
            raise self._refusal(name) from error
        if not self._holds(real):
            raise self._refusal(name)
        if any(part.startswith(".") for part in self._below(real).parts):
            raise ValueError(f"{name} is hidden, and hidden files stay closed")
        return real

    def table(self, name: str) -> str:
        """Returns the file with a table, or its web address.

        Raises:
            ValueError: If it is not a table that may be read.
        """
        if _is_web(name):
            if self.web:
                return f"https://{name[8:]}"
            raise ValueError(
                "Web addresses are switched off. Ask the user to download the "
                "file into an allowed folder, or to start Falak ML with "
                "--allow-web"
            )
        path = self.path(name)
        if os.path.isdir(path):
            raise ValueError(f"{name} is a folder. Name one table in it")
        if not os.path.isfile(path):
            others = self._neighbors(name)
            near = _meant(name, (p for p in others if suffix(p) in READABLE))
            raise ValueError(
                f"There is no file {name} in the allowed folders. {near}"
                "list_files shows every table"
            )
        if suffix(path) not in READABLE:
            endings = ", ".join(READABLE)
            raise ValueError(f"{name} is not a table. Falak reads {endings}")
        return str(path)

    def settings(self, name: str) -> str:
        """Returns a settings file, named itself or by its result folder.

        Raises:
            ValueError: If there is none.
        """
        path = self.path(name)
        if os.path.isdir(path):
            path = self.path(str(path / "settings.json"))
        if path.suffix.lower() != ".json" or not os.path.isfile(path):
            raise ValueError(
                f"{name} holds no saved settings. Pass the settings.json that "
                "an earlier forecast wrote"
            )
        return str(path)

    def results(self, name: str) -> dict[str, str]:
        """Finds the files of an earlier run by their names.

        Args:
            name: Folder with a result, or a file in it.

        Raises:
            ValueError: If the folder does not hold a result.
        """
        folder = self.path(name)
        if os.path.isfile(folder):
            folder = folder.parent
        if not is_result(folder):
            near = _meant(name, filter(os.path.isdir, self._neighbors(name)))
            raise ValueError(
                f"{name} holds no result of Falak ML. {near}list_files shows "
                "every result"
            )
        return {
            entry: str(self.path(str(folder / entry)))
            for entry in RESULTS
            if os.path.isfile(folder / entry)
        }

    def forecast(self, name: str) -> tuple[str, str | None]:
        """Returns the table with a forecast and, if there are any, settings.

        Args:
            name: Folder of an earlier forecast, or a table from any program.
        """
        if _is_web(name):
            return self.table(name), None
        path = self.path(name)
        if os.path.isfile(path):
            path = path.parent if path.name == "forecast.csv" else path
        if not is_result(path):
            return self.table(name), None
        files = self.results(str(path))
        if "forecast.csv" not in files:
            raise ValueError(f"The result in {name} is not a forecast")
        return files["forecast.csv"], files.get("settings.json")

    def _beside(self, source: str, ending: str) -> pathlib.Path:
        """Names a folder after a table and puts it beside the table."""
        place = pathlib.Path(source).parent
        if source.startswith("https://"):
            source = source.partition("?")[0]
            place = self.folders[0].resolve()
        name = pathlib.PurePath(source).name
        if name[-3:].lower() == ".gz":
            name = name[:-3]
        # Files of two months can be named 2026.01.csv and 2026.02.csv.
        if suffix(name) in READABLE:
            name = pathlib.PurePath(name).stem
        # A file name can hold line breaks and other tricks.
        name = re.sub(r"[^\w ()+-]+", "_", name) or "table"
        # The ending and a number need room, too.
        name = name.encode()[:_LONGEST_STEM].decode(errors="ignore")
        return place / f"{name}-{ending}"

    def new_folder(self, name: str | None, source: str, ending: str) -> str:
        """Names the folder for the results of a run.

        Args:
            name: Folder that the user asked for, if any.
            source: Table that the run reads. The default folder lies beside
                it and has its name with an ending.
            ending: Word for the kind of result.

        Raises:
            ValueError: If the folder exists or can't be created.
        """
        path = self.path(name) if name else self._beside(source, ending)
        if name and _exists(path):
            raise ValueError(
                f"{name} already exists, and nothing is ever replaced. Choose "
                "a new name"
            )
        ready = next(folder for folder in path.parents if _exists(folder))
        parts = path.relative_to(ready).parts
        if any(len(p.encode(errors="replace")) > _LONGEST_NAME for p in parts):
            raise ValueError(
                f"{_words.plain(name)} is too long for the name of a folder. "
                "Pass output with a shorter one"
            )
        if not os.path.isdir(ready) or not os.access(ready, os.W_OK):
            raise ValueError(
                f"Can't write in {ready}. Pass output with a new folder that "
                "lies in a place where the user can save files"
            )
        return str(path)
