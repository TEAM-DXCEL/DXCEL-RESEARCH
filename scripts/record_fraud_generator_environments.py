"""Record interpreter/package versions and official source checksums."""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/preparation/fraud_detection/generator_environments.json"
PYS = {
    "tabpc": Path("/home/youngseok3/.conda/envs/tabpc/bin/python"),
    "tabsyn": Path("/home/youngseok3/.conda/envs/tabsyn/bin/python"),
    "evaluation": Path("/home/youngseok3/.conda/envs/tabdiff/bin/python"),
    "anonymeter": Path("/home/youngseok3/.conda/envs/anonymeter/bin/python"),
}
SOURCES = [
    ROOT / "TabPC/train_scripts/pc_sota.py",
    ROOT / "TabPC/src/models/probabilistic_circuit.py",
    ROOT / "TabSyn/tabsyn/vae/main.py",
    ROOT / "TabSyn/tabsyn/main.py",
    ROOT / "TabSyn/tabsyn/sample.py",
    ROOT / "TabSyn/process_dataset.py",
]
CODE = """
import json, platform
from importlib.metadata import PackageNotFoundError, version
names = ['torch', 'pandas', 'numpy', 'scipy', 'scikit-learn', 'xgboost', 'sdmetrics', 'anonymeter']
result = {'python': platform.python_version(), 'packages': {}}
for name in names:
    try: result['packages'][name] = version(name)
    except PackageNotFoundError: result['packages'][name] = None
print(json.dumps(result))
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    result = {"recorded_at_utc": datetime.now(timezone.utc).isoformat(), "environments": {},
              "official_source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in SOURCES}}
    for name, executable in PYS.items():
        child = subprocess.run([str(executable), "-c", CODE], capture_output=True, text=True, check=True)
        result["environments"][name] = json.loads(child.stdout)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
