from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

TRAIN_SCRIPT = ROOT / "scripts" / "train.py"
CONFIG_PATH = ROOT / "config" / "train_v2.yaml"


def _load_module():
    spec = importlib.util.spec_from_file_location("legacy_train_script", TRAIN_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load training module: {TRAIN_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    module = _load_module()
    sys.argv = [
        str(Path(__file__).name),
        "--config",
        str(CONFIG_PATH),
    ]
    raise SystemExit(module.main())
