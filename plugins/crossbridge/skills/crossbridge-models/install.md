# Installing crossbridge

crossbridge is pure Python (NumPy and SciPy) and installs from PyPI on Linux, macOS and Windows
(its CI tests Python 3.12–3.14 on all three). Ask before installing anything.

```bash
python -m pip install crossbridge            # the models
python -m pip install "crossbridge[fast]"    # + numba: faster Land2017, Lewalle2024, Rice2008, Tran2010
python -m pip install "crossbridge[demos]"   # + matplotlib, gotranx, zero-mech, tqdm, numba: the demo scripts
```

On Windows use `py -m pip` if `python` is not on the path; the quoting is the same in PowerShell.
The `test` extra adds pytest and gotranx, `docs` the Jupyter Book tools, `all` everything.

From a checkout (to run the demos, or for the latest models):

```bash
git clone https://github.com/ComputationalPhysiology/crossbridge
cd crossbridge
python -m pip install -e ".[demos]"
```

## Checking what is installed

```bash
python -c "import crossbridge; print(sorted(crossbridge.MODEL_REGISTRY))"
python -c "import crossbridge._linalg as L; print('numba used:', L.HAVE_NUMBA)"
```

Check by feature, not by `crossbridge.__version__`: the version is read from the installed
package's metadata, so a source checkout on the path, or an old install left behind, reports the
wrong one (`python -c "from crossbridge import Land2017; print(hasattr(Land2017, 'whole_organ_parameters'))"`
tells 0.7 from 0.6). crossbridge 0.6 and 0.7 have nine models; an environment with an older release (0.3 had four:
RDQ18, RDQ20MF, Lewalle2024, Land2017) lacks the rest, and packages that depend on crossbridge
(simcardemsx, fenicsx-pulse's demos, odezoo) may have pulled in such a release. If a model is
missing, upgrade (`python -m pip install -U crossbridge`) after asking.

numba is optional, and the models fall back to NumPy without it. Setting the environment variable
`CROSSBRIDGE_NO_NUMBA=1` forces the NumPy path even when numba is installed
(`$env:CROSSBRIDGE_NO_NUMBA = "1"` in PowerShell), which helps when comparing results or when
numba misbehaves on a new Python.

## The optional pieces

| For | Needs | Check |
|---|---|---|
| a calcium transient from a cell model | the user's model, or gotranx to generate one (and odezoo to fetch a published one) | `python -c "import gotranx"` |
| code from the `.ode` files | gotranx ≥ 2.4 (`Min`/`Max`); ≥ 2.10 for the second-order `rush_larsen_2` | `python -c "import gotranx; print(gotranx.__version__)"` |
| 0D mechanics | zero-mech | `python -c "import zero_mech"` |
| 3D mechanics | dolfinx (container or conda, not pip) and fenicsx-pulse or simcardemsx | `python -c "import dolfinx, pulse"` |
| figures | matplotlib | `python -c "import matplotlib"` |
