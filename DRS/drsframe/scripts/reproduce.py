"""Reproduce every drsframe result from scratch, on Windows, macOS and Linux.

    python DRS/drsframe/scripts/reproduce.py --data ../opendata/data/matches

Steps:
  1. check the data: the 20 SkillCorner open-data matches, with the tracking actually
     downloaded (git lfs pull) and not just the LFS pointers;
  2. full pipeline (`drsframe run`): geometry, exposure, expectation, response,
     attacks, ranking, validation  -> <out>/*.csv, frames.parquet, validation.json;
  3. figures -> <out>/figures/;
  4. (optional, --placebo) placebo with the defence from 90 s and 300 s earlier -> <out>/placebo/,
     and README Figure 2 -> <out>/figures/fig2_real_vs_placebo.png;
  5. (optional, --video MATCH) staff video of the critical episodes -> <out>/staff/
     (needs ffmpeg on the PATH);
  6. (optional, --tests) scene tests with pytest.

The cache in <cache> is recomputed on its own if the configuration changes.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent                      # DRS/drsframe
REPO = PKG.parent.parent               # repository root


def check_data(data: Path) -> list[int]:
    if not data.is_dir():
        sys.exit(f"Data folder not found: {data}\n"
                 "Clone https://github.com/SkillCorner/opendata and pass --data <opendata>/data/matches")
    ids = sorted(int(p.name) for p in data.iterdir() if p.is_dir() and p.name.isdigit())
    if not ids:
        sys.exit(f"No match in {data}")
    missing, pointers = [], []
    for m in ids:
        t = data / str(m) / f"{m}_tracking_extrapolated.jsonl"
        if not t.exists():
            missing.append(m)
        elif t.stat().st_size < 1_000_000:          # an LFS pointer weighs ~130 bytes
            pointers.append(m)
    if missing or pointers:
        sys.exit(f"Tracking missing for {missing} and only LFS pointers for {pointers}.\n"
                 "In the open-data folder run:  git lfs install  &&  git lfs pull")
    print(f"[1/6] data ok: {len(ids)} matches")
    return ids


def step(msg):
    print(f"\n{msg}", flush=True)
    return time.time()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="<opendata>/data/matches")
    ap.add_argument("--cache", default=str(REPO / "cache"))
    ap.add_argument("--out", default=str(REPO / "out" / "run"))
    ap.add_argument("--placebo", action="store_true", help="add the placebo (about twice the time)")
    ap.add_argument("--video", type=int, default=None, metavar="MATCH_ID", help="staff video of one match, e.g. 1996436")
    ap.add_argument("--n-episodes", type=int, default=3)
    ap.add_argument("--tests", action="store_true", help="run the scene tests")
    a = ap.parse_args(argv)
    data, cache, out = Path(a.data), Path(a.cache), Path(a.out)

    check_data(data)

    from drsframe import cli
    t = step("[2/6] full pipeline (20 matches: about 5-15 minutes)")
    cli.main(["run", "--data", str(data), "--cache", str(cache), "--out", str(out)])
    print(f"      done in {time.time() - t:.0f} s -> {out}")

    t = step("[3/6] figures")
    sys.path.insert(0, str(HERE))
    import make_figures
    make_figures.main(["--out", str(out)])

    if a.placebo:
        t = step("[4/6] placebo: defence from 90 s and 300 s earlier")
        subprocess.run([sys.executable, str(HERE / "run_placebo.py"), str(data), str(cache), str(out / "placebo"), "90", "300"],
                       check=True)
        import make_fig2_placebo
        make_fig2_placebo.main(["--placebo", str(out / "placebo"), "--out", str(out / "figures" / "fig2_real_vs_placebo.png")])
    else:
        print("\n[4/6] placebo skipped (add --placebo)")

    if a.video is not None:
        if shutil.which("ffmpeg") is None:
            print("\n[5/6] video skipped: ffmpeg is not on the PATH (https://ffmpeg.org/download.html)")
        else:
            t = step(f"[5/6] staff video of match {a.video}")
            cli.main(["video", "--data", str(data), "--cache", str(cache), "--out", str(out),
                      "--match", str(a.video), "--n", str(a.n_episodes), "--style", "staff"])
    else:
        print("\n[5/6] video skipped (add --video 1996436)")

    if a.tests:
        step("[6/6] scene tests")
        subprocess.run([sys.executable, "-m", "pytest", "-q", str(PKG / "tests")], check=True)
    else:
        print("\n[6/6] tests skipped (add --tests)")
    print(f"\nResults in {out}")


if __name__ == "__main__":
    main()
