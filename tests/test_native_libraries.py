"""The release build stops when a compiled library is missing or not the one built."""
import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(path="packaging/native_libraries.py"):
    spec = importlib.util.spec_from_file_location(Path(path).stem, REPO / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


nl = _load()


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    """A source tree with (pretend) libraries, and a complete build of it."""
    repo, out = tmp_path / "repo", tmp_path / "FYTA"
    inside = out / "_internal"
    for root in (repo, inside):
        for name in nl.LIBRARIES:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(name.encode())
        thermal = REPO / "fyta" / "thermal"
        for source in [thermal / "_board_setup.cpp", *thermal.glob("_board_*.h")]:
            shutil.copy(source, root / "fyta" / "thermal")
    (inside / nl._LICENCE).parent.mkdir(parents=True)
    (inside / nl._LICENCE).write_text("licence")
    monkeypatch.setattr(nl, "REPO", repo)
    return out


def test_a_complete_build_passes(bundle):
    assert nl.main(["bundle", str(bundle)]) == 0


@pytest.mark.parametrize("name", [*nl.LIBRARIES, "fyta/thermal/_board_setup.cpp",
                                  "fyta/thermal/_board_upper.h", nl._LICENCE])
def test_a_missing_file_stops_the_build(bundle, capsys, name):
    (bundle / "_internal" / name).unlink()
    assert nl.main(["bundle", str(bundle)]) == 1
    assert "ERROR: " in capsys.readouterr().err


@pytest.mark.parametrize("name", [*nl.LIBRARIES, "fyta/thermal/_board_native.h"])
def test_a_different_file_stops_the_build(bundle, name):
    with (bundle / "_internal" / name).open("ab") as stream:
        stream.write(b"x")
    assert nl.main(["bundle", str(bundle)]) == 1


def test_the_clipper2_source_is_the_archive_the_build_script_accepts():
    lock = (REPO / "uv.lock").read_text(encoding="utf-8")
    url = nl.clipper_source_url()
    assert url.startswith("https://files.pythonhosted.org/")
    pinned = next(line for line in lock.splitlines() if url in line)
    script = (REPO / "tools" / "build_clipper_native.py").read_text(encoding="utf-8")
    assert pinned.split("sha256:")[1].split('"')[0] in script


def test_the_copper_union_library_is_built_on_the_drive_it_is_moved_to(tmp_path, monkeypatch):
    """A rename cannot cross drives, and the system's temporary folder may be on another."""
    script = _load("tools/build_clipper_native.py")
    source = tmp_path / "fyta" / "geometry" / "_clipper_native.cpp"
    source.parent.mkdir(parents=True)
    outputs = []

    def compile_it(_compiler, _clipper, output):
        outputs.append(output)
        output.write_bytes(b"library")

    monkeypatch.setattr(script, "_ROOT", tmp_path)
    monkeypatch.setattr(script, "_SOURCE", source)
    monkeypatch.setattr(script, "_extract_engine", lambda archive, clipper: None)
    monkeypatch.setattr(script, "_build", compile_it)
    monkeypatch.setattr(sys, "argv", ["build_clipper_native.py", "--sdist", "unused.tar.gz"])
    script.main()
    assert outputs[0].is_relative_to(tmp_path / "build")
    assert (source.parent / outputs[0].name).read_bytes() == b"library"
    assert not list((tmp_path / "build").iterdir())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_the_compiler_environment_is_read_from_a_batch_file(tmp_path):
    script = tmp_path / "with space (x86)" / "vars.bat"
    script.parent.mkdir()
    script.write_text("@echo off\necho banner\nset FYTA_TEST=a=b\n")
    env = nl.batch_environment(script)
    assert env["FYTA_TEST"] == "a=b"
    assert not any("banner" in key for key in env)
    script.write_text("@exit /b 1\n")
    with pytest.raises(nl.subprocess.CalledProcessError):
        nl.batch_environment(script)
