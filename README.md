# MAQCal

Codebase for simulating superconducting qubit readout calibration and benchmarking different calibration strategies (fixed baselines vs. agent-driven planning).

## Code Map

### Core Packages

- `physics/`
  - `physics/device.py`: `QubitCavityCoupledDevice` model, baseline response, structured noise injection, and helper conversions.
- `scan/`
  - `scan/frequency.py`: S21 vs. frequency simulation (`calculate_S21_frequency`) and spectroscopy utilities.
  - `scan/power.py`: complex S21 matrix vs. power and frequency (`calculate_S21_power`).
  - `scan/bias.py`: Z-bias sweeps and transmon frequency models (slow Z / zpa), with optional self-consistent chi.
  - `scan/IQ.py`: IQ sampling, circle-based state discrimination, and P1 estimation utilities.
  - `scan/rabi.py`: Rabi oscillation simulation and damped-fit helpers.

### Baselines (Non-Agent)

- `frequency_baseline.py`: readout frequency selection baselines (F1/F4/F5/F6).
- `power_baseline.py`: readout power selection baselines (P2 fit-driven selection + P3 elbow/tradeoff).

### RAG Utilities (Optional Prior)

- `RAG_data.py`: generate empirical offset records from raw chip JSONs.
- `RAG_build.py`: build/load a persisted Chroma DB in `chip_vecdb/` and run weighted-kNN offset prediction.
- `chip_vecdb/`: persisted Chroma DB used by A1 when RAG is enabled.
- `rag_vecdb/`: additional persisted DB directory (kept for compatibility/experiments).

### Experiments / Runners

- `exp01_f5_vs_a1_langgraph_openai_single_agent.py`: compare fixed frequency-sweep baselines vs. A1 under noise; exports CSV summaries.
- `exp02_budget_sweep_f5_vs_a1.py`: sweep the point budget (fixed noise); compares baselines vs. a budget-aware A1; exports CSV + figures.
- `exp04_p2_p3_baselines_vs_A2_power_agent.py`: compare power-selection baselines (P2/P3) vs. A2 under noise; exports JSON + figures.
- `exp06_finally.py`: end-to-end pipeline (A1 -> A2) plus no-agent baselines; exports metric matrices to CSV.
- `split_data.py`: randomly copy a subset of `*.json` samples into another folder (quick experiments).
- `offset_MHZ.py`: standalone helper to compute a (theory + random jitter) offset from a single chip JSON.

## Inputs / Outputs (High Level)

- Inputs: chip JSON files expected to contain `resonators.readout.*`, `qubits.Q1.*`, and `meta.sample_id` with a token like `roL8p5mm` (used by offset-related logic).
- Outputs: experiment scripts write to `result/`, `result_finally/`, and other experiment-specific folders (CSV/JSON + figures).

## Notes

- Python 3.10+ recommended (PEP 604 type hints are used).
- Agent scripts use `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL`). If not set, they fall back to heuristic planning.
