import hashlib
import shutil
from pathlib import Path
from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile

import collection_packages as packages
import pytest


@pytest.fixture
def space(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=100 * packages.GIB))


def test_low_space_waits_for_margin(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    reads = iter([79, 81, 82, 83])
    sleeps = []
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=next(reads, 90) * packages.GIB))
    monkeypatch.setattr(packages.time, "sleep", sleeps.append)
    packages.headroom(tmp_path)
    assert sleeps == [10, 10]


def test_batch_must_fit_before_starting(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    source = tmp_path / "image.png"
    source.write_bytes(b"image")
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=83 * packages.GIB))
    with pytest.raises(OSError, match="reserve"):
        packages.stage(tmp_path / "test.zip", {"gfx/image.png": source})
    assert list(tmp_path.iterdir()) == [source]


def test_package_round_trip_and_existing_destination(space, tmp_path: Path):
    dest = tmp_path / "test.zip"
    source = tmp_path / "image.png"
    source.write_bytes(b"new icon")
    entries = {"gfx/icon.png": source, "gfx/alias.png": source}
    packages.stage(dest, entries)
    with ZipFile(dest) as z:
        assert sorted(z.namelist()) == sorted(entries)
        assert all(z.read(name) == b"new icon" for name in entries)
    digest = hashlib.sha256(b"new icon").hexdigest()
    assert dest.with_suffix(".sha256").read_text().splitlines() == [f"{digest}  {key}" for key in sorted(entries)]
    source.write_bytes(b"next version")
    with pytest.raises(FileExistsError):
        packages.stage(dest, entries)
    with ZipFile(dest) as z:
        assert z.read("gfx/icon.png") == b"new icon"


def test_verification_rejects_wrong_content_and_damaged_files(space, tmp_path: Path):
    path = tmp_path / "sample.zip"
    with ZipFile(path, "w") as z:
        z.writestr("icon", b"data-123456")
    with pytest.raises(ValueError, match="entries"):
        packages.verify(path, {"icon": "", "absent": ""})
    with pytest.raises(ValueError, match="Content"):
        packages.verify(path, {"icon": "incorrect"})
    path.write_bytes(path.read_bytes().replace(b"data-123456", b"data-123457"))
    with pytest.raises(BadZipFile, match="CRC"):
        packages.verify(path, {"icon": hashlib.sha256(b"data-123457").hexdigest()})


def test_previews_and_catalogue_use_current_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(packages, "REPORTS", tmp_path)
    with ZipFile(tmp_path / "Gilde-Collection.zip", "w") as z:
        z.writestr("gfx/OBJ_1.png", b"old")
        z.writestr("collection.tsv", b"previous")
    result = packages.sources("Collection", {Path("gfx/OBJ_1.png")})
    assert result["collection.tsv"] == tmp_path / "Gilde-Collection.tsv"
    assert result["solid.jpg"] == tmp_path / "Gilde-Solid.jpg"
    assert result["gfx/OBJ_1.png"] == packages.ULTRA / "gfx/OBJ_1.png"
    with pytest.raises(ValueError, match="member list"):
        packages.sources("Collection", {Path("gfx/OBJ_2.png")})
