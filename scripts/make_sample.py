"""Write a small sample of FD001 and FD004 (the first engines of each file) to data/sample/.

Lines are copied unchanged, so the sample keeps the original text format.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cmapss_rul import paths  # noqa: E402

DATASETS = ("FD001", "FD004")


def read_lines(path: Path) -> list[bytes]:
    return path.read_bytes().splitlines(keepends=True)


def write_sample(source: Path, target: Path, engines: int) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        for kind in ("train", "test"):
            name = f"{kind}_{dataset}.txt"
            kept = [line for line in read_lines(source / name) if int(line.split()[0]) <= engines]
            (target / name).write_bytes(b"".join(kept))
            print(f"{name}: {len(kept)} rows")
        # Line i of the RUL file belongs to test engine i.
        name = f"RUL_{dataset}.txt"
        (target / name).write_bytes(b"".join(read_lines(source / name)[:engines]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=paths.data_dir())
    parser.add_argument("--target", type=Path, default=paths.REPO_ROOT / "data" / "sample")
    parser.add_argument("--engines", type=int, default=3)
    args = parser.parse_args()
    write_sample(args.source, args.target, args.engines)


if __name__ == "__main__":
    main()
