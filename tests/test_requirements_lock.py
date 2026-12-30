"""requirements.lock stays in sync with requirements*.txt and usable as constraints.

scripts/setup.ps1 installs requirements.txt with the lock as a constraints file:
every entry needs an exact version and hashes, and torch / torchvision are left
out because the installer picks their CPU/CUDA build per machine. When one of these
tests fails after a dependency change, regenerate the lock with the command in
CONTRIBUTING.md ("Updating dependencies").
"""
import codecs
import re
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "requirements.lock"
SETUP = ROOT / "scripts" / "setup.ps1"
SOURCES = ("requirements.txt", "requirements-dev.txt")
# setup.ps1 picks these based on the GPU; locking them would make uv swap GPU builds to match PyPI hashes.
PER_MACHINE = {"torch", "torchvision", "onnxruntime-gpu"}
REGENERATE = "requirements.lock is stale: regenerate it as described in CONTRIBUTING.md"


def _direct_requirements(source: str) -> dict[str, Requirement]:
    reqs = {}
    for raw in (ROOT / source).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):   # -r requirements.txt, pip options
            continue
        req = Requirement(line)
        reqs[canonicalize_name(req.name)] = req
    return reqs


def _lock_entries() -> dict[str, dict]:
    """name -> {"pin": SpecifierSet, "hashes": [...], "via": [...]} from uv's output format."""
    entries: dict[str, dict] = {}
    current = None
    for raw in LOCK.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if not raw[0].isspace():
            # A new pin, or an unindented comment (the header, the excluded-packages trailer).
            current = None
            if not line.startswith("#"):
                req = Requirement(line.rstrip("\\").strip())
                current = {"pin": req.specifier, "hashes": [], "via": []}
                entries[canonicalize_name(req.name)] = current
            continue
        if current is None:
            continue
        if line.startswith("--hash="):
            current["hashes"].append(line.rstrip("\\").strip())
        elif line.startswith("#"):
            via = line.lstrip("#").strip()
            via = via[len("via"):].strip() if via.startswith("via") else via
            if via:
                current["via"].append(via)
    return entries


def test_every_direct_requirement_is_pinned_in_the_lock():
    entries = _lock_entries()
    problems = []
    for source in SOURCES:
        for name, req in _direct_requirements(source).items():
            if name in PER_MACHINE:
                continue
            if name not in entries:
                problems.append(f"{source}: {req} is missing from the lock")
                continue
            version = next(iter(entries[name]["pin"])).version
            if not req.specifier.contains(version, prereleases=True):
                problems.append(f"{source}: {req} does not allow the locked {name}=={version}")
    assert not problems, REGENERATE + "\n" + "\n".join(problems)


def test_lock_has_no_leftover_direct_requirements():
    """A package dropped from requirements*.txt must not linger as a direct pin."""
    direct = {source: _direct_requirements(source) for source in SOURCES}
    leftovers = [
        f"{name} (via {via})"
        for name, entry in _lock_entries().items()
        for via in entry["via"]
        if via.startswith("-r ") and via[3:] in direct and name not in direct[via[3:]]
    ]
    assert not leftovers, REGENERATE + "\n" + "\n".join(leftovers)


def test_lock_pins_every_package_exactly_with_hashes():
    entries = _lock_entries()
    assert len(entries) > 20, "the lock parsed to almost nothing; did uv change its format?"
    for name, entry in entries.items():
        (pin,) = entry["pin"]
        assert pin.operator == "==", f"{name} is not pinned exactly: {pin}"
        assert entry["hashes"], f"{name} has no --hash; compile with --generate-hashes"


def test_lock_leaves_per_machine_packages_to_the_installer():
    assert not PER_MACHINE & set(_lock_entries()), (
        "torch / torchvision / onnxruntime-gpu are chosen per machine by scripts/setup.ps1 "
        "and must stay out of the lock (compile with --no-emit-package torch "
        "--no-emit-package torchvision)")


def test_lock_targets_the_python_the_installer_creates():
    command = next(line for line in LOCK.read_text(encoding="utf-8").splitlines()
                   if line.startswith("#") and "uv pip compile" in line)
    installer_python = re.search(r"^\$PythonVersion\s*=\s*'([\d.]+)'",
                                 SETUP.read_text(encoding="utf-8-sig"), re.M).group(1)
    for flag in (f"--python-version {installer_python}", "--python-platform windows",
                 "--generate-hashes", "--no-emit-package torch",
                 "--no-emit-package torchvision", *SOURCES):
        assert flag in command, f"lock was not compiled with {flag!r}: {command}"


def test_installer_reinstalls_when_the_lock_changes():
    raw = SETUP.read_bytes()
    # PS 5.1 reads .ps1 files without a BOM as ANSI, which garbles non-ASCII messages.
    assert raw.startswith(codecs.BOM_UTF8), "scripts/setup.ps1 must stay UTF-8 with BOM"
    script = raw.decode("utf-8-sig")
    assert re.search(r"^\$LockFile\s*=\s*'requirements\.lock'", script, re.M)
    stamp = re.search(r"function Get-ExpectedStamp \{(.*?)\n\}", script, re.S).group(1)
    assert "$LockFile" in stamp, "the install stamp must hash the lock, or lock updates never install"


def test_installer_pins_uv_version_and_sha256():
    script = SETUP.read_text(encoding="utf-8-sig")
    assert "/releases/latest/download/" not in script, "uv download must be pinned to a specific version"
    assert re.search(r"^\$UvVersion\s*=\s*'[\d.]+'", script, re.M)
    for arch in ("x86_64", "aarch64"):
        assert re.search(rf"'{arch}'\s*=\s*'[0-9a-f]{{64}}'", script), f"missing SHA-256 for uv {arch}"
    install_uv = re.search(r"function Install-Uv \{(.*?)\n\}", script, re.S).group(1)
    assert "Get-FileHash" in install_uv
    assert install_uv.index("Get-FileHash") < install_uv.index("Expand-Archive")
