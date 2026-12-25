# Phase 3B Gate 0 — Feasibility & Local Audit Log

> **Date:** 2026-12-22 | **Gate 0 Status:** **PASS (GO)** *(Colab report received 2026-12-22 16:23 UTC)* | **Branch:** `phase3b-subsurface-opm` (branched from `main` / `v0.4.0`) | **Active `outputs/` Baseline:** `v0.4.0` *(locked & untouched)*

## 1. Gate 0 Scope & Branch Hygiene
- Clean working tree verified on `main` (`564cbe2`, tagged `v0.4.0`).
- Created and switched to branch `phase3b-subsurface-opm` (local only; no merge to `main` or push yet).
- Updated `.gitignore` to exclude raw subsurface logs, OPM Flow decks/binaries, and Phase 3B smoke/export bundles while preserving small synthetic `.DATA` test fixtures under `tests/`:
  - Ignored: `data/subsurface/`, `data/norne/`, `*.las`, `*.LAS`, `*.dlis`, `*.DLIS`, `*.DATA`, `*.EGRID`, `*.INIT`, `*.UNSMRY`, `*.SMSPEC`, `*.UNRST`, `*.PRT`, `*.DBG`, `*.RFT`, `*.RSSPEC`, `phase3b_artifacts*/`, `phase3b_artifacts*.zip`, `outputs_phase3b_smoke/`.
  - Negated (trackable): `!tests/**/*.DATA`.
- Verified via `git check-ignore -v`: all 6 sample raw/binary/artifact paths matched ignore rules; `tests/fixtures/mini.DATA` matched `!tests/**/*.DATA`.
- No Phase 3B training/modeling modules written; no `outputs/` baseline files modified.

---

## 2. Local `data/` Inventory (Exact Observed)

Full recursive inspection of `data/`:

| Path | Type | Size (bytes) | Notes |
| :--- | :---: | :---: | :--- |
| `data/raw/.gitkeep` | FILE | `0` | Placeholder |
| `data/raw/Volve production data.xlsx` | FILE | `2,342,595` | Existing production history Excel |

- **Volve subsurface files present locally:** **NONE** (`0` `.las`/`.LAS`, `0` `.dlis`/`.DLIS`, `0` petrophysical CSV/Parquet, `0` formation tops, `0` well-header/directional survey files).
- **Watch-Item — Known Volve LAS vs. DLIS Split (Verify Upon Download):**
  When downloading petrophysical well logs from Equinor Volve Data Village into `data/subsurface/` (gitignored), explicitly verify format availability (`.las`/`.LAS` vs. `.dlis`/`.DLIS`), curve mnemonics (`GR`, `RT`/`RD`, `RHOB`, `NPHI`, `DT`, `PHIF`, `SW`, `KLOGH`), depth basis (MD vs. TVD/TVDSS), and null sentinels for:
  - `15/9-F-14` *(check LAS vs. DLIS coverage & composite log completeness)*
  - `15/9-F-4` *(water injector — check LAS vs. DLIS split)*
  - `15/9-F-5` *(water injector / post-cutoff converted producer — check LAS vs. DLIS split; preserve injector-only pre-cutoff rule)*
  - Plus remaining active producers (`15/9-F-1 C`, `15/9-F-11`, `15/9-F-12`, `15/9-F-15 D`) for reservoir-property cross-checks.

---

## 3. Local Dependency & Dry-Run Wheel Audit

- **Interpreter:** `C:\Python312\python.exe` (Python `3.12.3`, **no `.venv`**).
- **Pinned core packages (UNTOUCHED):** `torch==2.6.0+cu118`, `scikit-learn==1.8.0`, `scipy==1.17.0`, `pandas==3.0.0`, `numpy==2.1.2`, `pytest==9.1.1`, `typing_extensions==4.15.0`.
- **Current install status:** `lasio`, `dlisio`, `resdata`, `res2df`, `opm` are all **NOT INSTALLED**.
- **Dry-run check:** `C:\Python312\python.exe -m pip install --dry-run lasio dlisio resdata` → **`ExitCode: 0`** (no packages were installed; local environment unchanged):
  - `lasio-0.34` (`py3-none-any`, `46 kB`) — wheel available; no core pin changes.
  - `dlisio-1.0.5` (`cp312-cp312-win_amd64`, `1.1 MB`) — pre-built Windows Python 3.12 wheel; no core pin changes.
  - `resdata-7.0.2` (`cp312-cp312-win_amd64`, `3.2 MB`) — pre-built Windows Python 3.12 wheel **is** available, pulling transitive `resfo-utilities-1.4.0` (`cp312-win_amd64`, `44.3 MB`), `resfo-5.0.4`, `natsort-8.4.0`, and `typing_extensions-4.16.0` (minor bump from `4.15.0`).
  - Individual dry-runs (`lasio`, `dlisio`, `resdata`, and `lasio dlisio` pair) all exited `0` with **zero modifications** to `torch`, `scikit-learn`, `scipy`, `pandas`, or `numpy`.
- **Decision:** Keep all subsurface/OPM packages uninstalled locally during Gate 0; binary `.UNSMRY`/`.SMSPEC` extraction executes primarily on Linux Colab alongside OPM Flow.

---

## 4. Colab OPM Flow Feasibility Run Instructions

Execute [`notebooks/colab_phase3b_feasibility.ipynb`](notebooks/colab_phase3b_feasibility.ipynb) on:
- **Account:** **Primary Colab Pro**
- **Runtime:** **`Runtime` → `Change runtime type` → CPU (High-RAM)** *(no GPU needed for OPM Flow / Norne CPU MPI; L4 stays reserved for heavy multi-seed ML CV sweeps; 2nd Colab account is optional overflow only)*.

Steps:
1. Upload/open `notebooks/colab_phase3b_feasibility.ipynb` in primary Colab Pro and select **CPU (High-RAM)**.
2. Run **Cells 1 → 6** sequentially:
   - Cell 1 probes Ubuntu codename, kernel, CPU/RAM/disk, non-fatal `nvidia-smi`, `locale`, and core ML versions.
   - Cell 2 sets `C.UTF-8` locale, adds `ppa:opm/ppa`, installs `mpi-default-bin` + `libopm-simulators-bin`, and verifies `flow --version` / `mpirun --version` (explicit codename error diagnostic if PPA lacks binaries).
   - Cell 3 tests `resdata` + `res2df` (fallback: `opm`) under a `scikit-learn` pip constraint guard and flags any `resdata 7.x` vs. `res2df` incompatibility.
   - Cell 4 shallow-clones `OPM/opm-data`, runs `flow` on `spe1/SPE1CASE1.DATA` into `/tmp/spe1_smoke`, and reads `.UNSMRY`/`.SMSPEC` via `res2df` (fallback: `resdata` → `opm`).
   - Cell 5 statically parses `norne/NORNE_ATW2013.DATA` + schedule `INCLUDE`s (NO full run) for timeline/cadence, well roster, `WCONHIST` control modes, `RPTRST` presence, and proposed zero-leakage `T_cut` (~12–18 mo blind window).
   - Cell 6 writes and prints `phase3b_colab_feasibility_report.md`.
3. Copy `phase3b_colab_feasibility_report.md` back to the Top Orchestrator and paste the key results into Section 5 below.
4. Uncomment `runtime.unassign()` in Cell 6 (or disconnect manually) to release compute units.

---

## 5. Colab Gate 0 Results *(Verified — [`phase3b_colab_feasibility_report.md`](phase3b_colab_feasibility_report.md), 2026-12-22 16:23 UTC)*

| Check | Result | Notes |
| :--- | :---: | :--- |
| Ubuntu codename / vCPUs / GPU | `Ubuntu 24.04.5 LTS` (`noble`), `8` vCPUs, CPU-only | Python `3.13.18`, `LANG/LC_ALL=en_US.UTF-8`; pre-existing `sklearn 1.6.1`, `pandas 2.2.3`, `scipy 1.16.3`, `numpy 2.4.6`, `torch 2.14.1+cpu` |
| `flow --version` / `mpirun --version` | **`PASS`** — `flow 2026.10` / Open MPI `4.1.6` | `/usr/bin/flow` installed cleanly via `ppa:opm/ppa` |
| `resdata` / `res2df` / `opm` & `sklearn` guard | `resdata 7.0.2`, `res2df 1.5.1`, `opm 2026.10` | All `ok=True`, `res2df api_ok=True`; `sklearn` untouched (`1.6.1 -> 1.6.1`); zero `resdata 7.x` vs. `res2df` breakage |
| `SPE1CASE1.DATA` wall time & active reader | Exit `0` in **`1.41s`** via **`res2df`** | Shape `[123, 41]`, dates `2015-01-02 -> 2024-12-29`, `FOPR` present (last `5558.13`), `FWCT` absent *(expected for gas-injection SPE1)* |
| Norne `START` / `DATES` range / step count | `1997-11-06` / `1997-11-14 -> 2006-12-01` (`247` steps) | Cadence (days): `min=1.0`, `median=12.0`, `max=31.0`; top `[(1,38), (31,22), (30,15), (2,14), (9,13), (3,11)]` |
| Norne wells / `WCONHIST` modes / `WCONINJH` | `36` WELSPECS, `35` producers, `9` injectors, `8` dual-role | Dual-role: `C-1H, C-3H, C-4AH, C-4H, F-1H, F-2H, F-3H, F-4H`. `WCONHIST`: `{'RESV': 1970, 'ORAT': 139}` (post-`T_cut`: `{'RESV': 246, 'ORAT': 15}`); `WCONINJH`: `{}` *(all 9 injectors use `WCONINJE`)* |
| Norne `RPTRST` presence & proposed `T_cut` | `RPTRST=True` (`81` records); `T_cut=2005-09-01` | ~`15.0` mo blind window (`12m=2005-12-01`, `18m=2005-06-01`), pre=`218` / post=`29` steps; OPEN producers pre=`32`, post=`14`, **shared=`11`**, **post-only=`['B-1AH', 'B-1BH', 'K-3H']`**; `WCONINJH` OPEN injectors=`0` |

---

## 6. Gate 0 Go/No-Go Verdict & Phase 3B Design Implications

- **Verdict: `GO` (PASS)** for **Track A (OPM Flow / Norne)** on primary Colab Pro **CPU High-RAM**. `flow 2026.10`, `mpirun 4.1.6`, `resdata 7.0.2`, `res2df 1.5.1`, and `opm 2026.10` all work end-to-end on Ubuntu 24.04 `noble` with zero `resdata 7.x` vs. `res2df` API breakage.
- **Colab `scikit-learn` Environment Split:** CPU High-RAM ships with `scikit-learn==1.6.1` by default, so OPM Flow runs must export **plain CSV/Parquet summary tables** (no sklearn pickles). Heavy ML CV/training runs on **L4** continue pinning `scikit-learn==1.8.0`.
- **Finding 1 — `WCONHIST` is 93.4% `RESV` / 6.6% `ORAT` (Zero-Leakage Switch Required):** Running `WCONHIST` past `T_cut` leaks realized reservoir voidage/rates. Post-`T_cut` producers **must** be switched from `WCONHIST` to predictive `WCONPROD` (e.g., BHP/THP control frozen from `<= T_cut`) using an OPM restart at `T_cut` (`RPTRST` is already present with `81` records).
- **Finding 2 — All 9 Injectors Use `WCONINJE` (`0` `WCONINJH`) + 8 Dual-Role Wells:** The Phase 3B Norne deck builder must parse and govern `WCONINJE` post-`T_cut` (explicit policy choice: frozen pre-`T_cut` injection vs. known injection plan) and correctly handle the 8 dual-role wells (`C-1H`, `C-3H`, `C-4AH`, `C-4H`, `F-1H`, `F-2H`, `F-3H`, `F-4H`).
- **Finding 3 — Post-`T_cut`-Only Producers (`B-1AH`, `B-1BH`, `K-3H`):** Mirroring Volve's `15/9-F-5` rule, exclude these 3 wells from supervised producer evaluation. The **`11` shared OPEN producers** form the blind comparison cohort.
- **Finding 4 — Irregular Report Cadence (`median=12d`, `29` post-`T_cut` steps):** Explicitly align time steps (native report steps vs. monthly aggregation vs. simulator `TSTEP`) and lock `T_cut` (`2005-09-01` 15m vs. `2005-06-01` 18m) before building the benchmark harness.
- **Finding 5 — Volve Subsurface Logs Pending (Track B):** Track A (Norne OPM Flow) is completely unblocked now; Track B (Volve LAS/DLIS integration) awaits downloading Volve well logs into `data/subsurface/`.
