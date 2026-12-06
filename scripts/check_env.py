"""Quick environment check for training (called from .cmd)."""
import subprocess
import sys
from pathlib import Path

try:
    import torch
except Exception as e:
    print(f"   [FAIL] cannot import torch: {e}")
    sys.exit(1)

print(f"   torch  : {torch.__version__}")
if not torch.cuda.is_available():
    print("   [FAIL] CUDA not available. Are you using E:\\venvs\\shufflenet?")
    sys.exit(1)

props = torch.cuda.get_device_properties(0)
print(f"   GPU    : {props.name}")
print(f"   VRAM   : {props.total_memory / 1e9:.2f} GB")
print(f"   sm     : {props.major}.{props.minor}")

repo = Path(__file__).resolve().parents[1]
try:
    commit = subprocess.check_output(
        ["git", "rev-parse", "--short=10", "HEAD"],
        cwd=str(repo), stderr=subprocess.DEVNULL, text=True,
    ).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        cwd=str(repo), stderr=subprocess.DEVNULL, text=True,
    ).strip()
except Exception as e:
    print(f"   [FAIL] git not usable: {e}")
    print("          Training would record NO_GIT_REPO, losing traceability.")
    print("          Make sure PortableGit\\mingw64\\bin is in PATH.")
    sys.exit(1)

if status:
    print(f"   commit : {commit}-dirty")
    print("   [WARN] uncommitted changes -> provenance will be marked dirty")
else:
    print(f"   commit : {commit}")

print("   [OK] environment ready")
