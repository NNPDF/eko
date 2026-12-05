import os
import tarfile

import pytest

from eko.io import raw


@pytest.fixture
def sane_tar(tmp_path):
    tarpath = tmp_path / "eko.tar"

    myfile = tarfile.TarInfo(name="./ciao")
    with tarfile.open(tarpath, "w") as tar:
        tar.addfile(myfile)

    return tarpath


def test_nopath(sane_tar, tmp_path, cd):
    prev_dir = os.getcwd()
    with cd(tmp_path), tarfile.open(sane_tar) as taro:
        raw.safe_extractall(taro)
    assert os.getcwd() == prev_dir


@pytest.fixture
def malicious_tar_path_traversal(tmp_path):
    tarpath = tmp_path / "eko.tar"

    myfile = tarfile.TarInfo(name="/ciao")
    with tarfile.open(tarpath, "w") as tar:
        tar.addfile(myfile)

    return tarpath


def test_traversal(malicious_tar_path_traversal, tmp_path):
    with (
        tarfile.open(malicious_tar_path_traversal) as taro,
        pytest.raises(tarfile.AbsolutePathError, match="ciao"),
    ):
        raw.safe_extractall(taro, path=tmp_path)


@pytest.fixture
def malicious_tar_symlink(tmp_path):
    tarpath = tmp_path / "eko.tar"
    sympath = "blub.txt"
    with tarfile.open(tarpath, "w") as tar:
        link = tarfile.TarInfo("bla")
        link.type = tarfile.SYMTYPE
        link.linkname = sympath
        tar.addfile(link)

    return tarpath


def test_symlink(malicious_tar_symlink, tmp_path):
    with (
        tarfile.open(malicious_tar_symlink) as taro,
        pytest.raises(tarfile.AbsoluteLinkError, match="bla"),
    ):
        raw.safe_extractall(taro, path=tmp_path)
