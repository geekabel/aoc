"""The workstation scripts of artery-ext/scripts: their syntax, their shared library and the files they install."""

import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).parents[1]
SCRIPTS_DIR = ROOT / "artery-ext" / "scripts"
SCRIPTS = ["install.sh", "cp_demo.sh", "logger.sh", "link.sh", "vru.sh", "grid.sh"]


@pytest.mark.parametrize("name", SCRIPTS + ["lib.sh"])
def test_script_has_valid_shell_syntax(name):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not found")
    done = subprocess.run([bash, "-n", str(SCRIPTS_DIR / name)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("name", SCRIPTS)
def test_script_uses_the_library_and_a_short_header(name):
    text = (SCRIPTS_DIR / name).read_text(encoding="utf-8")
    assert '. "$(dirname "$0")/lib.sh"' in text and re.search(r'^TASK="[a-z]+"$', text, re.M)
    header = len(re.findall(r"^#", text.split("TASK=")[0], re.M)) - 1  # the comment lines before TASK, shebang apart
    assert header <= 5, "the header of %s has %d comment lines; the details go in --help" % (name, header)
    assert "usage()" in text and "<<EOF" in text or name == "install.sh"


def test_no_other_language_inside_the_scripts():
    """The C++, Python and XML sources are read from the repository, never pasted into the scripts."""
    for name in SCRIPTS + ["lib.sh"]:
        text = (SCRIPTS_DIR / name).read_text(encoding="utf-8")
        assert "<<'PYEOF'" not in text and "@@FILE:" not in text and "#include" not in text and "<?xml" not in text


def test_the_files_the_scripts_copy_exist():
    """Every file a script copies into Artery is in the repository."""
    ext = ROOT / "artery-ext"
    for f in ["omnetpp.ini"]:
        assert (ext / "grid" / f).is_file()
    for f in [
        "vru.nod.xml",
        "vru.edg.xml",
        "vru.con.xml",
        "vru.poly.geo.xml",
        "vru.rou.xml",
        "vru.sumo.cfg",
        "omnetpp.ini",
    ]:
        assert (ext / "vru" / f).is_file()
    for f in ["link.nod.xml", "link.edg.xml", "link.rou.xml", "link.sumo.cfg", "omnetpp.ini"]:
        assert (ext / "link" / f).is_file()
    for f in [
        "services-grid-10.xml",
        "services-grid-25.xml",
        "services-grid-50.xml",
        "services-grid-100.xml",
        "services-control.xml",
        "services-load.xml",
        "services-link.xml",
        "services-cp.xml",
        "services-vru1.xml",
        "services-vru2.xml",
        "services-vru3.xml",
        "sensors-vru.xml",
        "sensors-aoc.xml",
    ]:
        assert (ext / "config" / f).is_file()
    for f in [
        "AocCpService.cc",
        "AocCpService.h",
        "AocCpService.ned",
        "AocLogger.cc",
        "AocLogger.h",
        "AocLogger.ned",
        "AocLoadService.cc",
        "AocLoadService.h",
        "AocLoadService.ned",
        "AocWorld.ned",
        "CMakeLists.txt",
        "cpservice-protected.patch",
    ]:
        assert (ext / "aoc" / f).is_file()
    for f in ["make_grid_scenario.py", "make_vru_scenario.py", "a7_cpm_logs.py"]:
        assert (ext / "tools" / f).is_file()


@pytest.mark.parametrize("name", SCRIPTS)
def test_help_prints_the_usage(name, tmp_path):
    proc = subprocess.run(
        ["bash", str(SCRIPTS_DIR / name), "--help"],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "AOC_SIM": str(tmp_path / "nowhere")},
    )
    assert proc.returncode == 0 and proc.stdout.startswith("Usage: bash %s" % name), proc.stdout + proc.stderr
    assert not (tmp_path / "nowhere").exists()
