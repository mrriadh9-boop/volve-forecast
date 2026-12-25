# Phase 3B Gate 0 — Colab OPM Flow Feasibility Report
- **Generated (UTC):** 2026-12-22 16:23 UTC
- **Runtime Target:** Primary Colab Pro — CPU High-RAM

## 1. Runtime Probe
- **OS / Codename:** `Ubuntu 24.04.5 LTS` (`noble`)
- **Python:** `3.13.18` | **vCPUs:** `8` | **GPU:** `CPU-only (expected)`
- **Locale:** `LANG=en_US.UTF-8`, `LC_ALL=en_US.UTF-8`, encoding=`utf-8`
- **Pre-existing Core:** {'scikit-learn': '1.6.1', 'pandas': '2.2.3', 'scipy': '1.16.3', 'numpy': '2.4.6', 'torch': '2.14.1+cpu'}

## 2. OPM Flow Install (`ppa:opm/ppa`)
- **Status:** `PASS`
- **`flow`:** `/usr/bin/flow` — `flow 2026.10`
- **`mpirun`:** `mpirun (Open MPI) 4.1.6`

## 3. Summary Reader Compatibility
- **`resdata`:** `7.0.2` (ok=`True`)
- **`res2df`:** `1.5.1` (ok=`True`, api_ok=`True`)
- **`opm` (fallback):** `2026.10` (ok=`True`)
- **`scikit-learn` Guard:** `1.6.1` -> `1.6.1`
- **Compat Note:** resdata 7.x + res2df imported & API symbols present (live .UNSMRY read verified in Cell 4)

## 4. `SPE1CASE1.DATA` Smoke Test
- **Flow Exit / Wall Time:** `0` / `1.41s`
- **Active Reader:** `res2df` | **Shape:** `[123, 41]`
- **Date Range:** `2015-01-02` -> `2024-12-29`
- **Vectors:** `FOPR` present=`True` (last=`5558.1279296875`), `FWCT` present=`False` (last=`None`)

## 5. Norne Deck & Zero-Leakage Audit (Static, No Full Run)
- **`START`:** `1997-11-06` | **`DATES`:** `1997-11-14` -> `2006-12-01` (`247` unique steps)
- **Cadence (days):** min=`1.0`, median=`12.0`, max=`31.0` | top=[(1, 38), (31, 22), (30, 15), (2, 14), (9, 13), (3, 11)]
- **Wells:** WELSPECS=`36`, Producers=`35`, Injectors=`9`, Dual-role=`['C-1H', 'C-3H', 'C-4AH', 'C-4H', 'F-1H', 'F-2H', 'F-3H', 'F-4H']`
- **`WCONHIST` Modes:** `{'RESV': 1970, 'ORAT': 139}`
- **`WCONINJH` (fluid/status):** `{}`
- **Restart Keywords:** `RPTRST` present=`True` (`81` total restart/report records)
- **Proposed `T_cut`:** `2005-09-01` (~`15.0` mo blind window; 12m=`2005-12-01`, 18m=`2005-06-01`)
- **Pre/Post Steps:** pre=`218`, post=`29`
- **OPEN Producers:** pre=`32`, post=`14`, shared=`11`, post-only=`['B-1AH', 'B-1BH', 'K-3H']`
- **OPEN Injectors:** pre=`0`, post=`0`, shared=`0`, post-only=`[]`
- **Post-`T_cut` `WCONHIST` Modes:** `{'RESV': 246, 'ORAT': 15}`
