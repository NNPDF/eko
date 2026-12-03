"""Utilities to manipulate unstructured IO.

The content is treated independently on the particular data content, but
as generic unknown data in an abstract file format, e.g. a tar archive or
YAML data file, as opposed to structured YAML representing a specific
runcard.
"""

import os
from collections.abc import Sequence
from pathlib import Path
from tarfile import AbsoluteLinkError, AbsolutePathError, TarFile, TarInfo


def is_within_directory(directory: os.PathLike, target: os.PathLike) -> bool:
    """Check if target path is contained in directory.

    Thanks to TrellixVulnTeam for the `idea
    <https://github.com/NNPDF/eko/pull/154>`_.

    Parameters
    ----------
    directory:
        the directory where the target is supposed to be contained
    target:
        the target file to check
    """
    abs_dir = Path(directory).resolve()
    abs_target = Path(target).resolve()

    return abs_dir == abs_target or abs_dir in abs_target.parents


def safe_extractall(
    tar: TarFile,
    path: os.PathLike | None = None,
    members: Sequence[TarInfo] | None = None,
    *,
    numeric_owner: bool = False,
):
    """Extract a tar archive.

    All undocumented parameters have the same meaning of the analogue ones in
    :meth:`TarFile.extractall`.

    Parameters
    ----------
    tar:
        the tar archive object to be extracted
    path:
        the path to extract to, if not specified the current directory is used
    """
    if path is None:
        path = Path.cwd()
    path = Path(path)

    for member in tar.getmembers():
        if member.issym() or member.islnk():
            raise AbsoluteLinkError(member)
        member_path = path / member.name
        if not is_within_directory(path, member_path):
            raise AbsolutePathError(member)

    tar.extractall(path, members, numeric_owner=numeric_owner, filter="data")
