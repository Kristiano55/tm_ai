"""Every test file in its own process, two at a time: PASS / FAIL + seconds per file, the last lines of the failed ones.
Usage: python tests/run_all.py [part of a name ...]   (all: ~20 min; exit 1 if anything failed)"""
import os, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ENV = dict(os.environ, PYTHONPATH=str(REPO / "tests"), PYTHONUTF8="1", OMP_NUM_THREADS="1")


def run(f):
    t = time.time()
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as out:     # a file: a left-over child can't block the end
        try:
            code = subprocess.run([sys.executable, str(f)], cwd=REPO, env=ENV, stdout=out, stderr=out, timeout=1200).returncode
        except subprocess.TimeoutExpired:
            code = "took over 20 min"
        out.seek(0)
        text = out.read()
    print(f"{'FAIL' if code else 'PASS'} {f.stem} ({time.time() - t:.0f} s)", flush=True)
    lines = text.splitlines()
    return code and "\n".join([f"\n== {f.stem}: exit {code}", *(x for x in lines[:-25] if x.startswith("FAIL")), *lines[-25:]])


if __name__ == "__main__":
    files = [f for f in sorted((REPO / "tests").glob("test_*.py")) if not sys.argv[1:] or any(a in f.stem for a in sys.argv[1:])]
    with ThreadPoolExecutor(2) as ex:
        bad = [b for b in ex.map(run, files) if b]
    print(*bad, f"\n{len(files) - len(bad)} of {len(files)} test files passed", sep="\n")
    sys.exit(bool(bad) or not files)
