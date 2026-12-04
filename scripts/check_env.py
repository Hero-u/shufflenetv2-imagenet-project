"""Quick environment check for training (called from .cmd)."""
import sys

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
print("   [OK] environment ready")
