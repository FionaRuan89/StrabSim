<div align="center">

# StrabSim

**An open, scriptable binocular simulator of strabismus surgery**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB.svg?logo=python&logoColor=white)](requirements.txt)
[![Numba](https://img.shields.io/badge/accelerated-Numba-00A3E0.svg)](sim/fast.py)
[![Viewer](https://img.shields.io/badge/viewer-offline%20HTML-orange.svg)](viewer/StrabSim-viewer.html)

[Quick start](#quick-start) •
[Viewer](#viewer) •
[Repository structure](#repository-structure) •
[Reproducing the analyses](#reproducing-the-analyses) •
[Data](#data)

</div>

StrabSim computes eye alignment before and after strabismus surgery. You give it a patient, a pathology and a surgical plan; it returns the deviation in nine gaze positions. The model combines measured muscle paths, active rectus and inferior oblique pulleys, Robinson's innervation–length–tension relation, orbital tissue elasticity and a common Hering-law command to both eyes. Its three global parameters are calibrated to published dose–effect, tension and duction data, and are then kept fixed.

## Features

- **Binocular.** Both eyes receive one Hering-law command, so primary and secondary deviations, comitance and incomitance follow from the mechanics.
- **Explicit surgery.** Recession, resection or plication, and oblique myectomy or tenotomy act on the muscle geometry; a plan is a list of `(eye, muscle, procedure, dose)`.
- **Plain Python API.** A patient is a value: apply a pathology, apply a plan, measure. Plans can be evaluated in a loop.
- **Two implementations.** A readable NumPy/SciPy reference and a compiled [Numba](https://numba.pydata.org/) version for batch work, checked against each other by the test suite.
- **120 virtual patients.** Four classes (comitant, A/V pattern, abducens palsy, trochlear palsy) × three severities × ten anatomies, each with noisy measurements, hidden true parameters and a fitted model. Regeneration is byte-identical.
- **Offline viewer.** One HTML file that shows every virtual patient and evaluates surgical plans in the browser.

## Quick start

```bash
git clone https://github.com/FionaRuan89/StrabSim.git
cd StrabSim
pip install -r requirements.txt        # Python 3.13
```

Bilateral lateral rectus recession for exotropia:

```python
from sim.model import load_eye
from sim.binocular import normal_patient
from sim import pathology as pa, surgery as su
from sim.calibrate import primary_h

eye = load_eye()                                    # calibrated standard eye
patient = pa.tonic(normal_patient(eye), -14.0)      # comitant exotropia: tonic vergence offset, degrees

print(primary_h(patient, "R"))                      # -24.9  prism dioptres (eso > 0, exo < 0)

plan = [("R", "LR", "recess", 6.0), ("L", "LR", "recess", 6.0)]
print(primary_h(su.apply_plan(patient, plan), "R")) # -3.3   after 6 mm recession of both lateral recti
```

Nine-gaze deviations with the compiled implementation (a few seconds, including compilation):

```python
from sim import fast

p = pa.palsy(normal_patient(eye), "R", "LR", 0.2)   # partial right abducens palsy (LR active gain 0.2)
p = pa.contracture(p, "R", "MR", 8.0)               # secondary medial rectus contracture, 8 mm

post = su.apply_plan(p, [("R", "LR", "resect", 6.0), ("R", "MR", "recess", 5.0)])

for q in (p, post):
    dev = fast.deviations9(q)                       # shape (2, 9, 3): fixing eye R/L × gaze × (H, V, T)
    print(dev[1, :, 0].reshape(3, 3).round(1))      # horizontal deviation, left eye fixing
```

```text
[[61.5 35.9 24.4]          [[26.7  4.3 -4.1]
 [61.1 35.3 23.7]           [27.2  4.2 -4.5]
 [66.2 38.9 26.7]]          [28.3  4.9 -4.3]]
       before                      after
```

Rows are up, primary and down gaze; columns are gaze right, straight ahead and left (25°). H: eso > 0; V: right eye higher > 0; T: excyclotorsion of the non-fixing eye > 0.

<details>
<summary><b>What can be simulated</b></summary>

| Module | Operators |
|---|---|
| `sim.pathology` | `tonic` (tonic vergence offset), `palsy` (reduced muscle force), `contracture` (shortened muscle–tendon unit), `overaction` and `io_contracture` (oblique overaction) |
| `sim.surgery` | `recess`, `resect` (resection or plication) and `remove` (oblique myectomy or tenotomy), combined into a plan `[(eye, muscle, procedure, dose_mm), ...]` |
| `sim.anatomy` | axial length, passive tissue stiffness, anteroposterior pulley position |
| `sim.measure` | nine-gaze deviation with clinical measurement noise, duction scores from −4 to +4 |

Dose bounds for each procedure are in `sim/params/dose_bounds.yaml`.

</details>

## Viewer

[`viewer/StrabSim-viewer.html`](viewer/StrabSim-viewer.html) is a single offline file (v1.0.0, English and Chinese). Download it and open it in any browser; it needs no installation or network.

- All 120 virtual patients: measured, true and fitted nine-gaze deviations and Hess charts
- Muscle geometry of the standard eye in 49 gaze positions
- Dose–response curves of every procedure
- Evaluation of any surgical plan in the browser, with a JavaScript port of the model that matches the Python implementation term by term (`tests/test_viz.py`)

Rebuild it with `python scripts/export_viewer.py --workers 16`.

## Repository structure

```text
├── sim/                 # the model (frozen version L1)
│   ├── model.py         #   eye geometry, active pulleys, Robinson muscle force, orbital tissue
│   ├── statics.py       #   monocular forward and inverse problems
│   ├── binocular.py     #   binocular alignment under Hering's law
│   ├── pathology.py     #   pathology operators
│   ├── surgery.py       #   surgery operators and plans
│   ├── anatomy.py       #   anatomical variation
│   ├── calibrate.py     #   calibration targets and residuals
│   ├── measure.py       #   clinical measurement simulation
│   ├── benchmark.py     #   virtual-patient generator
│   ├── fit.py           #   pathology fitting from measurements
│   ├── fast.py          #   compiled Numba implementation
│   └── params/          #   standard eye and dose bounds
├── benchmark/           # virtual patients (cases*/) and fitted parameters (fits*/)
├── scripts/             # calibration, benchmark, fitting, external validation, mechanical analysis, viewer export
├── tests/               # test suite
├── viz/                 # data and export code of the viewer
├── viewer/              # offline HTML viewer
└── data/README.md       # how to obtain the external validation data
```

Some comments and docstrings are in Chinese.

## Reproducing the analyses

Run all commands from the repository root. Times are for one core unless stated.

| Step | Command | Notes |
|---|---|---|
| Tests | `python -m pytest -q tests` | about 10 min |
| Calibration | `python scripts/run_calibration.py L1` and `... L1prime` | about 30 s each; `L1prime` is the passive-pulley variant |
| Benchmark | `python scripts/make_benchmark.py` | regenerates `benchmark/cases*` byte-identically; 2–3 min |
| Pathology fitting | `python scripts/fit_benchmark.py [processes]` | hours; the results in `benchmark/fits*/` are included |
| Identifiability summary | `python scripts/summarize_fits.py` | |
| Fitting with noisier measurements | `python scripts/revision_noise_fits.py fit [processes]`, then `... summary` | post hoc: errors in duction scores and correlated deviation errors; about 45 min on 32 cores; the results in `benchmark/fits_duction*/` are included |
| Seed check | `python scripts/refit_seed_check.py [processes]` | refits 28 patients with another seed |
| Implementation agreement | `NCPUS=32 python scripts/verify_implementations.py 50` | compiled vs. reference implementation on 50 random patients, with and without surgery; about 5 min on 32 cores |
| IXT1 validation | `python scripts/validate_ixt1.py simulate`, then `... analyze` | needs the IXT1 data |
| V-pattern validation | `python scripts/validate_vpattern.py simulate`, then `... analyze` | needs the V-pattern data |
| Result tables | `python scripts/validation_tables.py` | all predictors and sensitivity analyses of both validations |
| Mechanical analysis | `python scripts/mech_analysis.py` | |
| Split-half recalibration | `python scripts/validate_ixt1.py kgrid`, then `... splithalf` | post hoc; needs the IXT1 data and `simulate` |
| Additional model runs | `python scripts/revision_sim.py [processes]`, then `revision_mc_inflated.py [processes]` and `revision_vp35.py [processes]` | post hoc: alternative inputs, calibration sensitivity, anatomical and calibration uncertainty, V-pattern gaze angles; needs both datasets and the steps above; minutes on 32 cores |
| Additional statistics | `python scripts/revision_stats.py`, then `python scripts/revision_tables.py` | post hoc: accuracy bands, subgroups, missing outcomes, site clustering, measurement error; Supplementary Tables |

Outputs are written to `validation/`. `requirements.txt` pins the package versions used for the stored results.

## Data

The external validation data belong to third parties and are not redistributed. [`data/README.md`](data/README.md) explains where to obtain them and where to put them.

- **PEDIG IXT1**: [Jaeb Center for Health Research](https://public.jaeb.org/pedig/stdy/153), under its data use terms. Work using these data must include the attribution the Jaeb Center requires.
- **V-pattern exotropia**: [Zenodo](https://doi.org/10.5281/zenodo.15678859), CC BY 4.0.

## Scope

StrabSim is a research tool. It is not a medical device and is not intended for planning surgery in individual patients.

## Acknowledgements

The muscle geometry is derived from the OpenSim oculomotor model of Filip et al. (2018, CC BY 4.0) and the measurements of Iskander et al. (2018); the rectus pulley positions are from Clark et al. (2000).

## License

[MIT](LICENSE)
