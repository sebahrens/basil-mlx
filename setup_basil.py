"""Fetch only the pinned Basil inference sources and apply the Apple changes."""
from hashlib import sha256
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
UPSTREAM = "https://github.com/Rhine-AI-Lab/basil.git"
COMMIT = "e3a743a21e294576e3daacb8799cbf51a4f2185c"


def digest(folder):
    h = sha256()
    for path in sorted(folder.rglob("*.py")):
        h.update(path.relative_to(folder).as_posix().encode() + b"\0")
        h.update(sha256(path.read_bytes()).digest())
    return h.hexdigest()


def main():
    target = ROOT / "src"
    if target.exists():
        if digest(target) == EXPECTED:
            print("Pinned Apple sources already installed.")
            return
        raise SystemExit("Unexpected src directory. Move it aside before running setup.")
    with TemporaryDirectory(dir=ROOT, prefix=".basil-") as temp:
        def git(*args):
            run(["git", *args], cwd=temp, check=True)

        git("init", "-q")
        git("fetch", "--quiet", "--depth=1", UPSTREAM, COMMIT)
        git("checkout", COMMIT, "--", "src")
        git("apply", "-p0", "--unidiff-zero", str(ROOT / "apple.patch"))
        src = Path(temp) / "src"
        if digest(src) != EXPECTED:
            raise SystemExit("Patched Basil sources failed the integrity check.")
        src.rename(target)
    print("Installed pinned Basil inference sources in src.")


EXPECTED = 'dd136713e93296f12370b3ba588083d6781ed8b09bae85b2fa9812e8147ae4a2'

if __name__ == "__main__":
    main()
