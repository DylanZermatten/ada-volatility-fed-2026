# ada-volatility-fed

## What it does

This project compares a pooled LSTM with HAR models for forecasting the daily Garman-Klass volatility of 100 large S&P 500 stocks, one and five trading days ahead.
It also tests whether the FOMC meeting calendar and the size of the Fed's Summary of Economic Projections (SEP) revisions add forecasting power.

Universe: the 100 stocks with the highest median dollar volume in 2002 among the **S&P 500 constituents of November 2026 with a full price history since 2 January 2002**.
Eligibility uses survival up to 2026 (survivorship bias): the results are a historical comparison conditional on this universe, not a real-time one.

Periods: forecast origins of the test run from 2 January 2008 to 30 October 2026 (h = 1) or 26 October 2026 (h = 5); the last target ends on 2 November 2026.
"Validation 2007" means the last 252 common origins before the test year, whose targets end in 2007 (origins 28.12.2006 to 28.12.2007 at h = 1, 21.12.2006 to 21.12.2007 at h = 5).

## Video

Project presentation: [watch the video on YouTube](https://www.youtube.com/watch?v=brTo3IvtBNE)

## Machine

All results were produced on a MacBook Pro (Intel x86_64), macOS 15.8.3, Python 3.12.16, CPU only, 1 PyTorch thread.
Reproduction was tested on 24 December 2026 in the course Nuvolos workspace (1 vCPU, Python 3.12.12), from a fresh clone and the saved LSTM forecasts: the eight notebooks 02 and 04 to 10 ran without error, the main tests T1 to T4 were reproduced, and the 160 tests passed.

## Install

```bash
python3.12 -m venv ~/venvs/ada
source ~/venvs/ada/bin/activate
pip install -r requirements.txt
```

On Linux (e.g. Nuvolos), install the CPU build of PyTorch first: `pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu`

## Run

All commands start in the root of a fresh clone, `ada-volatility-fed-2026/`, with the virtual environment of the section Install active.
`code/01_get_data.ipynb` documents the download; it is not run, because the raw data are versioned in `data/raw/` (SHA-256 checked by `check_snapshot()`).

### Fast path (no LSTM training)

Download the saved forecasts from the [LSTM forecast release](https://github.com/DylanZermatten/ada-volatility-fed-2026/releases/tag/forecasts-v1). The archive contains 360 main-grid files, 24 tuning files and 684 robustness files. Its SHA-256 is `ac3fd27e371b8ecc5b35bf803732eebe479493ebc67030646a1ad62ac34fccfc`.

Run these commands from the repository root to restore `outputs/forecasts/` and `outputs/robustness/`:

```bash
release="https://github.com/DylanZermatten/ada-volatility-fed-2026/releases/download/forecasts-v1"
archive="ada-lstm-forecasts-v1.tar.gz"
curl -fLO "$release/$archive" &&
curl -fLO "$release/$archive.sha256" &&
shasum -a 256 -c "$archive.sha256" &&
tar -xzf "$archive"
```

After extraction, run the notebooks in this order:

```bash
jupyter nbconvert --to notebook --execute --inplace code/02_clean_merge.ipynb   # panel (data/processed/)
jupyter nbconvert --to notebook --execute --inplace code/04_har.ipynb           # HAR (minutes)
jupyter nbconvert --to notebook --execute --inplace code/06_evaluation.ipynb    # LSTM evaluation, T1-T4, Holm
jupyter nbconvert --to notebook --execute --inplace code/08_announcements_crises_errors.ipynb
jupyter nbconvert --to notebook --execute --inplace code/09_robustness.ipynb    # R1-R5, Table 5
jupyter nbconvert --to notebook --execute --inplace code/07_figures_tables.ipynb # Figures 1–4 and final paper tables
```

Evaluation checks the protocol and data of the saved forecasts. The main grid and tuning must share one training code identifier. Each robustness variant must also have a consistent identifier. The protocol label for the main run is `2026-12-02-lstm` in the code, tables and forecast files. The label was standardised after training. The saved code identifiers refer to the source files used for training.

The training launchers compare the current source files byte for byte via their hash, including comments. A different hash triggers retraining. Run new training in a separate working copy to preserve the saved results.

### Full path (retrains everything)

1. Panel and HAR: `02_clean_merge` and `04_har`, as above.
2. LSTM: tuning on a panel cut at 31.12.2007 (validation 2007 only), written to `tables/lstm_tuning.csv`, then the 360 grid tasks
(base and calendar 2008-2026, calendar08 and calendar_sep 2016-2026; h = 1 and 5; seeds 42, 43, 44) with the configuration retained for each horizon.
Detached, 3 processes with 1 PyTorch thread each; on the Mac kept awake with `caffeinate -is` (drop it on Linux):

```bash
mkdir -p outputs/logs && (cd code && nohup caffeinate -is python -m src.launch_lstm --procs 3 > ../outputs/logs/lstm_launch.log 2>&1 &)
```

Running the same command again resumes: a saved task is reused only if its protocol, code, data, task parameters, keys and targets match;
a lock per task makes a second launcher wait for the first one's output and check it.
A reduced end-to-end check (`--smoke-tickers`, `--years-limit`, `--max-epochs`) must be given its own `--out` and `--tables` folders.

3. Evaluation and analyses: `06_evaluation`, then `05_lstm_walkforward` (demonstrations; it reads the task inventory written by 06), then `08_announcements_crises_errors`, then `10_signed_revisions` (signed SEP revisions per series, exploratory; HAR only, after `04_har`).
4. Robustness LSTM (684 tasks: R1 Parkinson, R2 rolling window, R3 drawn stocks, R4 windows of 10 and 44 days, R5 whole purged sample), after step 2 (R5 reuses the best epochs of the main grid):

```bash
(cd code && nohup caffeinate -is python -m src.robust_lstm --procs 3 > ../outputs/logs/robustness.log 2>&1 &)
```

Once robustness training finishes, run `09_robustness` (Table 5), then `07_figures_tables` to produce the figures and format the final paper tables.

### Tests

Run `02_clean_merge` first: it creates the processed panel and the SEP revision data that the tests read. Then run `python -m pytest code/tests -q` from the repository root (160 tests).

## Running time

| Step | Mac | Nuvolos (24.12.2026) |
|---|---|---|
| `02_clean_merge` | 14 s | 16 s |
| `04_har` | 4 min 7 s (6.12.2026, nbconvert wall time) | 2 min 12 s |
| LSTM tuning and grid (`src.launch_lstm`) | 3 h 39 min (run of 5 to 6.12.2026, 3 processes; the grid alone 3 h 31 min) | not run |
| `05_lstm_walkforward` | 3 min 3 s | 29 s |
| `06_evaluation` | 4 min 52 s (21.12.2026) | 1 min 36 s |
| `07_figures_tables` | 1 min 9 s (6.12.2026) | 41 s |
| `08_announcements_crises_errors` | 1 min 52 s (6.12.2026) | 54 s |
| Robustness LSTM (`src.robust_lstm`) | 6 h 1 min (run of 6.12.2026, 3 processes) | not run |
| `09_robustness` | 10 min 17 s (21.12.2026) | 5 min 18 s |
| `10_signed_revisions` | 1 min 10 s (6.12.2026) | 28 s |

`tables/lstm_compute_time.csv` records the measured time of each LSTM run. `tables/lstm_time_projection.csv` is the projection of 1.12.2026 (analysis plan, item 11), made before the first run; its script is not kept.

## Data

Stock prices come from Yahoo Finance via yfinance; SEP projections come from FRED/ALFRED (Federal Reserve Bank of St. Louis); the FOMC meeting calendar is built from the Federal Reserve Board website. See `LICENSE_DATA.md` for sources and terms of use.

## Authorship

Analysis code: written by Dylan Zermatten, corrected and optimised with Claude Code. Tests: written by Claude Code. Exceptions are named in the file headers; all tools are listed in the paper's appendix.

## Requirements covered

- 4.24: running time and machine (sections Machine and Running time).
- 4.25: code, saved forecasts (archive provided with the submission, see Fast path), and a statement of the machine used.

## Figures and tables of the paper

| Paper | File | Produced by |
|---|---|---|
| Fig. 1 walk-forward scheme | `figures/fig1_walkforward.png` (data `tables/fig1_walkforward_windows.csv`) | `code/07_figures_tables.ipynb` |
| Fig. 2 mean volatility | `figures/fig2_mean_volatility.png` (data `tables/fig2_mean_volatility.csv`) | `code/07_figures_tables.ipynb` |
| Fig. 3 cumulative QLIKE difference | `figures/fig3_cumulative_qlike.png` (data `tables/fig3_daily_qlike_difference.csv`) | `code/07_figures_tables.ipynb` |
| Fig. 4 losses around FOMC meetings | `figures/fig4_announcement_qlike.png` (data `tables/fig4_announcement_qlike.csv`) | `code/07_figures_tables.ipynb` |
| Table 1 filters | `tables/table1_filters.csv` | `code/02_clean_merge.ipynb` |
| Table 2 computing time | `tables/lstm_compute_time.csv` | `src.launch_lstm` (`src/run_parallel.py`), summarised in `code/05_lstm_walkforward.ipynb` |
| Table 3 losses and tests | panel A: `tables/lstm_losses.csv`, `tables/dm_main_t1_t4.csv`; panel B: `tables/dm_har_revisions.csv`, `tables/har_revisions_losses.csv`, `tables/dm_lstm_fed.csv`, `tables/dm_har.csv`, `tables/har_losses.csv` | `code/06_evaluation.ipynb` (panel A, LSTM + Fed), `code/04_har.ipynb` (HAR rows of panel B) |
| Table 4 crises and announcements | `tables/subperiods_announcements_crises.csv` | `code/08_announcements_crises_errors.ipynb` |
| Table 5 robustness | `tables/table5_robustness.csv`, `tables/dm_t1_t4_without_floored.csv` | `code/09_robustness.ipynb`, `code/06_evaluation.ipynb` (row without floored days) |

The LaTeX bodies of Tables 1 to 5 (`paper/tables/table*.tex`) are formatted from these CSV files by `code/src/paper_tables.py`, called at the end of `code/07_figures_tables.ipynb`; they hold no number that is not in the CSV files.
The paper shows a selection: the per-stock and June 2020 versions of the revision test stay in `tables/dm_har_revisions.csv`, the statistics and signs of the MSE tests of Tables 4 and 5 in their CSV files. The CSV files in `tables/` that are not included in the repository are created by running the notebooks.

## Reference tables

T1-T4 with Holm: `tables/dm_main_t1_t4.csv` (final reference). `tables/dm_har.csv` holds the HAR-only tests and the exploratory HAR comparisons.
Every CSV written by the code starts with `#` lines giving its creation time and working commit; "uncommitted changes" means the tree was not clean at that time.
