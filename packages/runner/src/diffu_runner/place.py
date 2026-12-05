"""Where a run's files are: a directory of this machine, or an address in an object store (``s3://bucket/prefix``).

A run file and a run's directory may be either. An object store is reached with what the environment gives (for S3:
``AWS_ACCESS_KEY_ID``, ``AWS_SECRET_ACCESS_KEY``, ``AWS_REGION``, and for a store that is not Amazon's
``AWS_ENDPOINT_URL``, with ``AWS_ALLOW_HTTP=true`` if it is plain HTTP); Lance and Arrow both read these, so nothing
of them is passed here. A text file is written whole or not at all in both: a local one beside its place and moved
there, an object in one put.
"""

from __future__ import annotations

import os
from pathlib import Path

import lance
import pyarrow.fs as pafs

Place = str | Path


def is_remote(place: Place) -> bool:
    """Whether ``place`` is an address in an object store, not a path of this machine."""
    return "://" in os.fspath(place)


def at(place: Place, *parts: str) -> str:
    """``parts`` under ``place``, as text: a local place absolute, an address as it is."""
    text = os.fspath(place)
    if is_remote(text):
        return "/".join([text.rstrip("/"), *parts])
    return str(Path(text, *parts).absolute())


def _object(place: Place) -> tuple[pafs.FileSystem, str]:
    return pafs.FileSystem.from_uri(os.fspath(place))


def read_text(place: Place) -> str:
    """The text of the file at ``place``.

    Raises:
        FileNotFoundError: If there is no such file.
    """
    if not is_remote(place):
        return Path(place).read_text(encoding="utf-8")
    store, path = _object(place)
    with store.open_input_stream(path) as stream:
        return stream.read().decode("utf-8")


def write_text(place: Place, text: str) -> None:
    """Write ``text`` as the file at ``place``, whole or not at all; its directory is made if it is not there."""
    if is_remote(place):
        store, path = _object(place)
        with store.open_output_stream(path) as stream:
            stream.write(text.encode("utf-8"))
        return
    path = Path(place)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)


def files(place: Place, suffix: str) -> list[str]:
    """The files directly in the directory ``place`` whose names end in ``suffix``, sorted; none if it is not there."""
    if not is_remote(place):
        return sorted(str(path) for path in Path(place).glob(f"*{suffix}") if path.is_file())
    store, path = _object(place)
    scheme = os.fspath(place).split("://", 1)[0]
    held = store.get_file_info(pafs.FileSelector(path, allow_not_found=True))
    return sorted(
        f"{scheme}://{info.path}" for info in held if info.type == pafs.FileType.File and info.path.endswith(suffix)
    )


def holds_table(table: Place) -> bool:
    """Whether there is a Lance table at ``table``. A store that cannot be reached is an error, not "no table"."""
    if not is_remote(table):
        return Path(table).exists()
    try:
        lance.dataset(os.fspath(table))
    except ValueError:  # Lance: "Dataset at path ... was not found"
        return False
    return True
