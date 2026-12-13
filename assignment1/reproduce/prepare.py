"""Build separate, testable code trees from the packaged 8x64 baseline."""
from pathlib import Path
import argparse
import shutil

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("baseline", type=Path, help="baseline/source from the course model package")
parser.add_argument("out", type=Path, help="new directory for the three source trees")
args = parser.parse_args()
here = Path(__file__).resolve().parent
if not (args.baseline / "train.py").is_file():
    parser.error("Expected the baseline/source directory")
args.out.mkdir(parents=True, exist_ok=False)
for variant in ("cosine", "wide", "wsd"):
    root = args.out / variant
    shutil.copytree(args.baseline, root / "code", ignore=shutil.ignore_patterns("__pycache__"))
    if variant == "wide":
        shutil.copyfile(here / "wide_model.py", root / "code/model.py")
    if variant == "wsd":
        shutil.copyfile(here / "wsd_infrastructure.py", root / "code/helpers/infrastructure.py")
    (root / "tests").mkdir()
    shutil.copyfile(here.parent / "tests/test_student.py", root / "tests/test_student.py")
