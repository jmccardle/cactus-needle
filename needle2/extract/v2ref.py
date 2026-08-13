"""Locate the Needle 2 reference implementation (`upstream/v2`) and put it on sys.path.

Importing this module is a side effect: it prepends the directory containing the
`needle` package to `sys.path`, so `from needle.model import decode` resolves to the
reference Flax implementation that the extracted weights are validated against.

Why this exists
---------------
The reference source is NOT vendored into this repo -- it lives on the `upstream/v2`
branch (@ 741ee89). Every bench and driver here used to hardcode an absolute path into
a per-session scratchpad directory, which meant a single cleanup would take out both
the port's spec and its parity oracle. This resolves it properly instead.

Resolution order (first hit wins):

  1. $NEEDLE_V2_SRC                  -- explicit override
  2. ../../../needle-v2ref           -- the git worktree, sibling of the repo
  3. any other worktree of upstream/v2 that `git worktree list` knows about

To create the worktree:

    git worktree add --detach /home/john/Development/needle-v2ref upstream/v2

Raises RuntimeError with the fix instructions if nothing resolves, rather than
failing later with a confusing ImportError.
"""
import os
import pathlib
import subprocess
import sys

_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parent.parent


def _is_v2_src(p):
    """A directory qualifies if it holds the v2 `needle` package, not Needle 1's.

    Needle 1 has needle/model/architecture.py too, so check for a v2-only symbol.
    """
    arch = pathlib.Path(p) / "needle" / "model" / "architecture.py"
    if not arch.is_file():
        return False
    try:
        return "_sinkhorn" in arch.read_text()
    except OSError:
        return False


def _candidates():
    env = os.environ.get("NEEDLE_V2_SRC")
    if env:
        yield pathlib.Path(env)
    yield _REPO.parent / "needle-v2ref"
    try:
        out = subprocess.run(["git", "worktree", "list", "--porcelain"],
                             cwd=_REPO, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return
    for line in out.splitlines():
        if line.startswith("worktree "):
            yield pathlib.Path(line[len("worktree "):])


def find_v2_src():
    """Return the directory containing the v2 `needle` package."""
    seen = []
    for c in _candidates():
        seen.append(str(c))
        if _is_v2_src(c):
            return c.resolve()
    raise RuntimeError(
        "Could not locate the Needle 2 reference source (upstream/v2).\n"
        "Create the worktree:\n"
        f"    git -C {_REPO} worktree add --detach {_REPO.parent / 'needle-v2ref'} upstream/v2\n"
        "or set NEEDLE_V2_SRC to a checkout of it.\n"
        "Tried: " + ", ".join(seen))


V2_SRC = find_v2_src()

if str(V2_SRC) not in sys.path:
    sys.path.insert(0, str(V2_SRC))
