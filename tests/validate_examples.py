"""Run the real standalone demos serially and check their saved scientific outputs.

Run with python tests/validate_examples.py --output /path/to/new/directory.
Pass --pysr to require the real Julia backend as well.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
STATIC = {"super_basic": 1, "easy": 6, "easy_ordinal": 7, "non_linear": 3, "hard": 13}
# Signs for large, non-required associations, not structural coefficient tests.
TEMPORAL = {
    "temporal/easy": {("activity__lag1", "mood__t"): 1},
    "temporal/medium": {("activity__lag1", "stress__t"): -1,
                        ("stress__lag1", "sleep__t"): -1,
                        ("sleep__lag1", "performance__t"): 1,
                        ("stress__lag1", "performance__t"): -1},
    "temporal/hard": {("load__lag2", "symptom__t"): 1,
                      ("recovery__lag2", "outcome__t"): -1,
                      ("recovery__lag2", "stress__lag1"): -1,
                      ("stress__lag1", "symptom__t"): 1,
                      ("symptom__lag1", "outcome__t"): 1},
}
MEDIATION = {
    "mediation/static_full": ("full_mediation", .72, 0.),
    "mediation/static_partial": ("partial_mediation", .455, .45),
    "mediation/temporal_panel": ("full_mediation", .4875, 0.),
}


def read(path):
    return json.loads(path.read_text())


def check(name, directory, log):
    manifest, = directory.rglob("run_manifest.json")
    run = read(manifest)
    assert run["stage"] in {"completed", "mediation"} and not run["errors"]
    assert run["graph"]["nodes"] == run["variables"] and run["n_analysis"] > 0
    assert "Traceback (most recent call last)" not in log and "Error in " not in log
    images = list(directory.rglob("*.png"))
    assert images
    for path in images:
        with Image.open(path) as image:
            assert min(image.size) > 20 and any(lo != hi for lo, hi in image.convert("RGB").getextrema()), path
    matrices = {}
    for method in ("pearson", "spearman", "mi"):
        path = manifest.parent / "causal_effect" / method / (method + "_results.json")
        if not path.exists():
            continue
        report = read(path)
        assert report["variables"] == run["variables"]
        mat = np.asarray(report["values"], dtype=float)
        assert np.isfinite(mat).all()
        np.testing.assert_allclose(mat, mat.T, atol=1e-8)
        matrices[method] = mat
    if name in STATIC or name == "main":
        found, total = map(int, re.search(r"Recovered (\d+)/(\d+)", log).groups())
        assert total == STATIC.get(name, 6) and found / total >= .70
        assert set(matrices) == {"pearson", "spearman", "mi"}
        detail = f"{found}/{total} generating adjacencies"
    elif name in TEMPORAL:
        cols = run["variables"]
        assert not {"id", "time"}.intersection(cols)
        for (a, b), sign in TEMPORAL[name].items():
            for key in ("pearson", "spearman"):
                assert matrices[key][cols.index(a), cols.index(b)] * sign > .1, (key, a, b)
        detail = re.search(r"Teaching adjacencies present: (\d+/\d+)", log)[1] + " including required"
    elif name in MEDIATION:
        result = read(manifest.parent / "mediation/mediation_results.json")["analyses"]["1_x_m_y"]
        label, indirect, direct = MEDIATION[name]
        assert result["classification"]["label"] == label
        effect = result["effects"]["total_indirect_effect"]
        assert effect["ci_lower"] > 0 and abs(effect["estimate"] - indirect) < .12
        raw = result["effects"]["direct_effect"]["estimate"]
        assert abs(raw - direct) < .12
        assert result["inference"]["unit"] == ("cluster" if "panel" in name else "row")
        detail = f"{label}: indirect={effect['estimate']:.3f}, direct={raw:.3f}"
    elif name == "example_added_covariance":
        fit = read(manifest.parent / "causal_effect/sem_climber/sem_climber_results.json")
        assert fit["converged"] and fit["resid_cov_aug"]
        assert "Pair already present" in log or "Added covariances:" in log
        detail = "residual pair present"
    else:
        score = float(re.search(r"Held-out R\^2 on 150 new rows: ([-.\d]+)", log)[1])
        assert score > .9
        detail = f"held-out R2={score}"
    print(f"{name}: {detail}, {len(images)} nonblank PNGs", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pysr", action="store_true")
    args = parser.parse_args()
    out = args.output or Path(tempfile.mkdtemp(prefix="causal-pipe-examples-"))
    print("Results:", out.resolve(), flush=True)
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="42", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", JULIA_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    cases = [*STATIC, *TEMPORAL, *MEDIATION, "example_added_covariance", "main"]
    if args.pysr:
        cases.append("pysr_example")
    else:
        print("Skipping Julia/PySR (use --pysr to require it).")
    for name in cases:
        working = out / name
        working.mkdir(parents=True, exist_ok=False)
        script = ROOT / "main.py" if name == "main" else ROOT / "examples" / (name + ".py")
        log = working / "example.log"
        with log.open("w") as stream:
            process = subprocess.run([sys.executable, str(script)], env=env, cwd=working,
                                     stdout=stream, stderr=subprocess.STDOUT, timeout=600)
        if process.returncode:
            raise RuntimeError(f"{name} failed: {log}\n{log.read_text()[-1200:]}")
        check(name, working, log.read_text())


if __name__ == "__main__":
    main()
