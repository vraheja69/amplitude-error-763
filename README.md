# Amplifying small coherent gate errors (Phys 763 final project)

Code and raw data for the report in [`report/report_final.pdf`](report/report_final.pdf).
A known fractional amplitude error η is injected into every x/y pulse of qubit q1 on the Qolab
`qolab-dr1` device, and three methods are compared for how well they detect it:
AllXY, error amplification (repeated π pulses), and randomized benchmarking (RB).
All data were taken on 2026-12-16.

## Repository layout

| Path | What it is |
|---|---|
| `nodes/12a_allxy_amplitude_error.py` | New QUAlibrate node: AllXY with an injected amplitude error |
| `nodes/12b_error_amplification_vs_eta.py` | New node: N repeated π (and π/2) pulses vs η |
| `nodes/12c_rb_amplitude_error.py` | New node: single-qubit RB with every pulse scaled by (1 + η) |
| `scripts/analysis.py` | All fits and figures in the report (reads `data/`, writes `figures/` and `results.json`) |
| `scripts/theory.py` | Theory values: RB slope *c* and average vs worst-case error, from 2×2 rotation matrices |
| `scripts/run_node.py` | Runs one node from the command line with parameters `key=value` |
| `scripts/calib_chain.sh` | Recalibration sequence used before the measurements (Ramsey, T1, Power Rabi, IQ blobs) |
| `scripts/measure_chain.sh` | Measurement sequence (amplification, RB seeds 763 and 764, amplification again) |
| `runs.json` | Which run folders are used for each figure |
| `results.json` | Every fitted number quoted in the report |
| `data/2026-12-16/` | Raw QUAlibrate runs #22–#34: `ds_raw.h5` (raw data), `node.json` (parameters), `quam_state/` (device state used) |
| `notebooks/study_walkthrough.ipynb` | Step-by-step walkthrough of the analysis with explanations (start here to understand the project) |
| `figures/` | Figures in the report, as produced by `analysis.py` |

Runs used in the report: #30 AllXY, #31 and #34 amplification (before and after RB),
#32 and #33 RB (seeds 763 and 764), #29 IQ blobs (readout correction). Runs #22–#28 are the calibration chain.

## Level 1: re-run the analysis (no hardware needed, about 10 s)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/analysis.py
```

This repeats every fit from the raw data, rewrites the six PDFs in `figures/` and rewrites `results.json`.
Check: `git diff --stat results.json` should show no changes (the fitted values are reproduced exactly).

To go through the analysis step by step instead, open the walkthrough notebook
(`pip install jupyter`, then `jupyter notebook notebooks/study_walkthrough.ipynb`) and run it top to bottom.
It uses the same functions as `analysis.py` and ends with a check against `results.json`.

## Level 2: re-take the data (needs access to a Qolab device through IQCC)

1. Clone [qolab-start](https://github.com/qolaboration/qolab-start) (tested at commit `a0cff53`) and set it up as in its README.
2. Copy the three files in `nodes/` into `qualibration_graphs/superconducting/calibrations/1Q_calibrations/`.
3. Copy `scripts/` into a folder `final_project_763/scripts/` in the qolab-start root.
4. Set up the IQCC access token with `iqcc-cloud setup` (the token is **not** stored in this repository).
5. From the qolab-start root: `zsh final_project_763/scripts/calib_chain.sh`, then
   `zsh final_project_763/scripts/measure_chain.sh`.
   The Python used can be changed with `PYTHON=/path/to/python`.

The nodes can also be run from the QUAlibrate GUI with the parameters listed in the two shell scripts.
The new runs appear in `1Q_calibrations/data/<date>/`; to analyse them, copy them into `data/`
and update the folder names in `runs.json` (and the date in `scripts/analysis.py`).

## Credits

Nodes 12a–12c are built on the node template and the RB node (11a) of qolab-start
(BSD-3-Clause, see `nodes/LICENSE-qolab-start`).
