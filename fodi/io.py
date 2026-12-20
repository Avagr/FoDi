import logging
import os
import re
import shutil
import tempfile
from os.path import dirname, basename, exists
from pathlib import Path
from typing import Callable, Generator, Optional, Union

from cached_path import cached_path

log = logging.getLogger(__name__)

#########################
## API for local files ##
#########################
# Ported from
# https://github.com/allenai/OLMo-core/blob/2b43d59bff28f83fba39980a4ad9e53041ba56f7/src/olmo_core/utils.py


PathOrStr = Union[str, os.PathLike]


def normalize_path(path: PathOrStr) -> str:
    """
    Normalize a path.

    :param path: The path to normalize.
    """
    return str(path).rstrip("/").replace("file://", "")


def join_path(path1: PathOrStr, path2: PathOrStr) -> PathOrStr:
    """
    Join two paths.

    :param path1: The first path.
    :param path2: The second path.

    :returns: The joined result.
    """
    _require_local(path1)
    return Path(path1) / path2


def resource_path(folder: PathOrStr, fname: str, local_cache: Optional[PathOrStr] = None) -> Path:
    """
    Returns an actual path for local or remote file, potentially downloading it if a copy doesn't
    exist locally yet.
    """
    folder = normalize_path(folder)
    if local_cache is not None and (local_path := Path(local_cache) / fname).is_file():
        log.info(f"Found local cache of {fname} at {local_path}")
        return local_path
    else:
        return cached_path(f"{folder}/{fname}", quiet=True)


def is_url(path: PathOrStr) -> bool:
    """
    Check if a path is a URL.

    :param path: Path-like object to check.
    """
    path = normalize_path(path)
    return re.match(r"[a-z0-9]+://.*", str(path)) is not None


def _require_local(path: PathOrStr):
    if is_url(path):
        raise NotImplementedError(f"Remote storage is not part of this release: {path}")


def read_file(path: PathOrStr, mode="r") -> Union[str, bytes]:
    data = get_bytes_range(path, 0, None)
    if mode == "r":
        return data.decode("utf-8")
    elif mode == "rb":
        return data
    else:
        raise NotImplementedError(mode)


def get_bytes_range(path: PathOrStr, bytes_start: int, num_bytes: Optional[int]) -> bytes:
    """
    Get a range of bytes from a local file.

    :param source: Path to the file.
    :param bytes_start: Byte offset to start at.
    :param num_bytes: Number of bytes to get.
    """
    path = normalize_path(path)
    _require_local(path)
    with open(path, "rb") as f:
        f.seek(bytes_start)
        return f.read(-1 if num_bytes is None else num_bytes)


def write_file(dir: PathOrStr, fname: str, contents: Union[str, bytes, Callable], save_overwrite) -> PathOrStr:
    """
    Write something to a file in a local directory.

    :param dir: The path of the directory to write the file to.
    :param fname: The name of the file to write, relative to ``dir``.
    :param contents: The contents of the file to write, or function that writes to a byte file handle
    :param save_overwrite: Overwrite any existing file.

    :returns: The path of the file.
    """
    if fname is None:
        fname = basename(dir)
        dir = dirname(dir)
    dir = normalize_path(dir)
    fname = normalize_path(fname)
    _require_local(dir)

    Path(dir).mkdir(exist_ok=True, parents=True)

    mode = "wt" if isinstance(contents, str) else "wb"
    tmp_path = None
    try:
        tmp_file = tempfile.NamedTemporaryFile(
            mode=mode, delete=False, dir=dir
        )
        tmp_path = Path(tmp_file.name)
        if isinstance(contents, (str, bytes)):
            tmp_file.write(contents)
        else:
            contents(tmp_file)
        tmp_file.flush()

        target = Path(dir) / fname
        if target.is_file() and not save_overwrite:
            raise FileExistsError(target)
        target.parent.mkdir(exist_ok=True, parents=True)
        tmp_path.rename(target)
        return target
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def is_dir(path: PathOrStr) -> bool:
    _require_local(path)
    return Path(path).is_dir()


def dir_is_empty(dir: PathOrStr) -> bool:
    """
    Check if a local directory is empty.
    This also returns true if the directory does not exist.

    :param dir: Path to the directory.
    """
    _require_local(dir)
    if not exists(dir):
        return True
    if not os.path.isdir(dir):
        raise ValueError(f"Directory not found or is not a directory: {dir}")
    with os.scandir(dir) as scanner:
        return next(scanner, None) is None


def file_exists(path: PathOrStr) -> bool:
    """
    Check if a local file exists.

    :param path: Path to a file.
    """
    path = normalize_path(path)
    _require_local(path)
    return Path(path).exists()


def clear_directory(dir: PathOrStr):
    """
    Clear out the contents of a local directory.

    .. warning::
        This function is potentially very destructive!

    :param dir: Path to the directory.
    """
    dir = normalize_path(dir)
    _require_local(dir)
    if Path(dir).is_dir():
        shutil.rmtree(dir, ignore_errors=True)


def list_directory(
    dir: PathOrStr, recurse: bool = False, include_files: bool = True, include_dirs: bool = True
) -> Generator[str, None, None]:
    """
    List the contents of a local directory.
    If ``recurse=False``, only the immediate children of the directory are returned, otherwise
    every sub-folder is recursed into.

    :param dir: Path to the directory.
    :param recurse: Whether to recurse into sub-folders.
    :param include_files: Include regular files in the results.
    :param include_dirs: Include directories in the results.

    :returns: A generator over paths in the directory, of the form ``join_path(dir, p)``.

    :raises FileNotFoundError: If the ``source`` file doesn't exist.
    """
    dir = normalize_path(dir)
    _require_local(dir)
    for p in Path(dir).iterdir():
        if (p.is_file() and include_files) or (p.is_dir() and include_dirs):
            yield str(p)
        if recurse and p.is_dir():
            yield from list_directory(
                p, recurse=True, include_files=include_files, include_dirs=include_dirs
            )
