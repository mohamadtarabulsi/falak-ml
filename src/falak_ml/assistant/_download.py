# SPDX-License-Identifier: SUL-1.0
"""Fetches a table from a public https address."""

from http import client
import ipaddress
import pathlib
import socket
from urllib import parse
from urllib import request

from falak_ml.assistant import access

_SECONDS = 30
_BLOCK = 1 << 20
# Letters of an address that have a meaning there, as requests keeps them.
_KEPT = "!#$%&'()*+,/:;=?@[]~"
_PAGES = (b"<!doctype html", b"<html")
# Some networks reach old addresses through new ones that end with them.
_TRANSLATED = ipaddress.ip_network("64:ff9b::/96")


def _is_public(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Tells whether an address belongs to the open internet."""
    if address in _TRANSLATED:
        address = ipaddress.IPv4Address(address.packed[-4:])
    inside = getattr(address, "sixtofour", None)
    address = inside or address
    return address.is_global and not address.is_multicast


def _check(url: str) -> None:
    """Refuses addresses inside the user's own computer or network.

    Raises:
        ValueError: If the address is not public or not encrypted.
    """
    parts = parse.urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError(f"{url} is not an https address")
    try:
        found = socket.getaddrinfo(parts.hostname, None)
    except OSError:
        # Behind a proxy only the proxy can look up names.
        found = []
    for entry in found:
        address = ipaddress.ip_address(entry[4][0].partition("%")[0])
        if not _is_public(address):
            raise ValueError(f"{parts.hostname} is not a public address")


class _Redirect(request.HTTPRedirectHandler):
    """Checks every address on the way."""

    # The base class fixes this signature.
    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Follows a redirect to a public address only."""
        _check(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _ending(url: str) -> str:
    """Takes the format from an address, whose name could be a path."""
    name = parse.urlsplit(url).path.lower()
    ending = access.suffix(name)
    if ending not in access.READABLE:
        return ".csv"
    return ending + ".gz" * name.endswith(".gz")


def _encoded(url: str) -> str:
    """Writes spaces and accents of an address the way browsers send them."""
    parts = parse.urlsplit(url)
    path, query = (
        parse.quote(text, _KEPT) for text in (parts.path, parts.query)
    )
    return parts._replace(path=path, query=query).geturl()


def _refuse_page(path: pathlib.Path, url: str) -> None:
    """Refuses the page that a site shows around a file."""
    with path.open("rb") as stream:
        start = stream.read(1000).removeprefix(b"\xef\xbb\xbf").lstrip()
    if start.lower().startswith(_PAGES):
        raise ValueError(
            f"{url} shows a web page, not the file. Ask the user for the "
            "download link, or to save the file in an allowed folder"
        )


def fetch(url: str, folder: pathlib.Path, most: int) -> pathlib.Path:
    """Saves the file behind an address.

    Args:
        url: Public https address.
        folder: Where to put the file.
        most: Largest number of bytes to accept.

    Returns:
        The file. Without a known ending it is taken for CSV.

    Raises:
        ValueError: If the address is refused, fails or sends too much.
    """
    _check(url)
    path, size = folder / f"table{_ending(url)}", 0
    opener = request.build_opener(_Redirect())
    try:
        with (
            opener.open(_encoded(url), timeout=_SECONDS) as source,
            path.open("xb") as to,
        ):
            while block := source.read(_BLOCK):
                size += len(block)
                if size > most:
                    raise ValueError(
                        f"The file is larger than {most // 10**6} MB"
                    )
                to.write(block)
    except (OSError, client.HTTPException) as error:
        raise ValueError(f"Could not download {url}: {error}") from error
    _refuse_page(path, url)
    return path
