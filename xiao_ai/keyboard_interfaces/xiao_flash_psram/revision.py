import re
import subprocess
from pathlib import Path

Import("env")

try:
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=env.subst("$PROJECT_DIR"), text=True,
        stderr=subprocess.DEVNULL,
    ).strip()
except (FileNotFoundError, subprocess.CalledProcessError):
    revision = ""
if not re.fullmatch(r"[0-9a-f]{40,64}", revision):
    revision = "unversioned"
include = Path(env.subst("$BUILD_DIR")) / "generated"
include.mkdir(parents=True, exist_ok=True)
header = include / "pocketgpt_revision.h"
content = f'#define POCKETGPT_REVISION "{revision}"\n'
if not header.exists() or header.read_text() != content:
    header.write_text(content)
env.Append(CPPPATH=[str(include)])
