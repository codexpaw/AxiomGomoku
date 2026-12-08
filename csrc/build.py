"""Build and install both training extensions using the active interpreter."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build" / "native")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    build_dir = args.build_dir.resolve()
    subprocess.run(
        ["cmake", "-S", str(ROOT), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release",
         f"-DPython_EXECUTABLE={sys.executable}"], check=True,
    )
    subprocess.run(["cmake", "--build", str(build_dir), "--parallel", str(args.jobs)], check=True)
    subprocess.run(["ctest", "--test-dir", str(build_dir), "--output-on-failure", "--no-tests=ignore"], check=True)
    subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(ROOT)], check=True)


if __name__ == "__main__":
    main()
