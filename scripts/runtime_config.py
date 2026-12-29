"""Validate the user and project directory before generation.

Set CS_USERNAME and CS_PROJECT_DIR locally before model generation.
They take precedence over the placeholders in configs/runtime.json.
"""

import getpass
import json
import os
from pathlib import Path


def assert_project(root):
    root = Path(root).resolve()
    config = json.loads((root / "configs/runtime.json").read_text(encoding="utf-8"))
    username = os.environ.get("CS_USERNAME", config["username"])
    project = os.environ.get("CS_PROJECT_DIR", config["project_dir"])
    if not username or not project or username == "YOUR_USERNAME" or project.startswith("/path/to/"):
        raise RuntimeError("Configure your own CS_USERNAME and CS_PROJECT_DIR before generation")
    if getpass.getuser() != username or Path(project).expanduser().resolve() != root:
        raise RuntimeError("Run only as the configured user inside the configured project directory")
