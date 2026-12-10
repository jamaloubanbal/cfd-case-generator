"""Load OpenFOAM's environment into this process when it was not sourced beforehand.

Hosts that start the web app directly (Streamlit Community Cloud) cannot `source` OpenFOAM's
etc/bashrc first, so the app does it itself: it runs the bashrc in a bash subshell and copies
the resulting environment (PATH, WM_*, FOAM_*, LD_LIBRARY_PATH) into os.environ. Child
processes (blockMesh, solvers) then inherit it. A no-op when OpenFOAM's environment is already loaded.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess

_CANDIDATES = ("/usr/share/openfoam/etc/bashrc",            # Debian / Ubuntu package
               "/usr/lib/openfoam/openfoam*/etc/bashrc",     # openfoam.com packages
               "/opt/openfoam*/etc/bashrc")                  # openfoam.org packages


def ensure_openfoam() -> bool:
    """Make OpenFOAM's tools available; True when blockMesh is on PATH afterwards."""
    # WM_PROJECT_DIR, not PATH: Debian puts blockMesh in /usr/bin, but it still needs the
    # sourced environment to find OpenFOAM's etc/ files
    if os.environ.get("WM_PROJECT_DIR") and shutil.which("blockMesh"):
        return True
    for pattern in _CANDIDATES:
        for bashrc in sorted(glob.glob(pattern), reverse=True):
            try:
                out = subprocess.run(
                    ["bash", "-c", f'source "{bashrc}" >/dev/null 2>&1; env -0'],
                    capture_output=True, timeout=30, check=False).stdout
            except (OSError, subprocess.TimeoutExpired):
                continue
            env = dict(item.split("=", 1) for item in out.decode(errors="replace").split("\0")
                       if "=" in item)
            if "WM_PROJECT_DIR" in env:
                os.environ.update(env)
                return bool(shutil.which("blockMesh"))
    return False
