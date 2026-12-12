# Installation

Use Python 3.10 for the pinned dependency set. Install R (including development headers) **before** installing rpy2. The current package declares rpy2 even for Python-only analyses. Install Graphviz and ensure `dot` is on your PATH to save graph images. On Debian/Ubuntu these system packages are `r-base-dev` and `graphviz`.

## Local checkout

In the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip check
python -c "from causal_pipe import CausalPipe"
```

On Windows activate with `.venv\Scripts\activate`. For a published release use `python -m pip install causal-pipe` instead. The checked-out documentation can be newer than PyPI.

## Optional analysis backends

Install the R packages in the same R library visible to rpy2, before analysis:

```r
install.packages(c("lavaan", "dplyr"))  # SEM and mediation
install.packages("mice")                # R multiple imputation
install.packages("nonnest2")            # ML Vuong comparisons
```

For numeric-only data Python imputation is available with `use_r_mice=False`. The pipeline uses the first completed frame, not pooled multiple-imputation estimates.

For symbolic regression install Julia and run `python -m pip install -e '.[pysr]'`. Initialize with `python -c "import pysr"` while online to provision Julia dependencies. Ordinary discovery does not import the Julia runtime. The verified example uses serial execution and a held-out sample.

## Headless use

No GUI is needed. Use `show_plots=False` (the default) for PNG output and `save_plots=False` for a computation-only pipeline. On shared machines set `MPLBACKEND=Agg`, `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` before starting Python. FAS uses one worker by default.

Run `python main.py` for a static demo, then follow the [quick start](quickstart.md). See [validation](validation.md) for checks that exercise the real backends.
