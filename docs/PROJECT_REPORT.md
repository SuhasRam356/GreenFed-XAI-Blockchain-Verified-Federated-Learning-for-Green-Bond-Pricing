# GreenFed-XAI — Technical Project Report

**Author:** Suhas R.  
**Repository:** `d:\greenfed-xai`  
**Frozen Multi-Seed Benchmark:** `runs/phase8/paper-size-5seeds/summary.json` (`seeds = [42, 7, 13, 21, 99]`, `10,000` bonds/seed, `8` virtual banks, `100` federated rounds)

---

## 1. Executive Summary & Research Question

GreenFed-XAI predicts the **yield spread** (bond yield minus same-currency, comparable-maturity benchmark yield, in basis points `bp`) of synthetic solar green bonds across eight virtual bank portfolios without pooling raw bank records. Each prediction links an Ed25519-signed IoT carbon reading, an oracle validation check, a gradient-norm-screened federated PyTorch MLP (`128-64-32-1`, ReLU, `0.2` dropout), an exact Shapley attribution (`SHAP`), and a Hyperledger Fabric `2.5.16` commitment receipt.

**Research question:** *On identical simulated portfolios, how much do verified environmental readings and screened model updates change prediction error, and how much time and storage does the audit trail cost?*

Key measured findings across **5 independent seeds** (`1,500` held-out test bonds per seed):
1. **Adversarial resilience:** Under 2 corrupted banks (`+120 bp` persistent label error), unscreened Plain FedAvg degrades to **`30.60 ± 0.66 bp`** RMSE (`100%` noisy update acceptance). Fixed gradient-norm screening ($\tau = 2.5$) rejects **`100%`** of noisy updates with **`0%`** false rejections and restores RMSE to **`9.84 ± 0.24 bp`** — a **67.8% RMSE reduction**.
2. **Threshold sensitivity finding (honest failure mode):** A tight 99th-percentile validation-calibrated cutoff (`~0.81` on seed 42) rejected legitimate early-round updates on seeds `7` and `21`, skipping `89–90` rounds and degrading RMSE to **`14.83 ± 6.80 bp`**. Fixed $\tau = 2.5$ was strictly more reliable across all 5 seeds.
3. **Sensor validation vs. steady bias:** The oracle achieved **`99.87% ± 0.07%`** bond coverage (`13.0 ± 6.6` missing bonds/seed) and rejected **`144.8 ± 18.8`** sudden-jump readings, but consistently `+20%` upward-biased sensors (`25/500`) passed signature and jump rules with **`-9.70 ± 0.63`** score-point residual error.
4. **Ledger overhead:** Adding Fabric `2.5.16` commit enforcement to 100 rounds increased runtime from **`7.03 s`** (local) to **`61.86 s`** (**`548.2 ms/round`**, **`1.82` round-tx/s**), with `4.62 KB` mean signed verdict size and `133.56 MiB` total `fabric/network` directory storage.

---

## 2. System Architecture

| Layer | Module | Role & Cryptographic / Algorithmic Mechanism |
|---|---|---|
| **Synthetic Simulator** | `demo.py` | Project-grouped `70/15/15` split (`10,000` bonds, `500` solar projects, `48` hourly events/device, `5%` noise, `5%` `+20%` biased sensors). |
| **Environmental Oracle** | `oracle.py`, `phase2.py` | Ed25519 device keys, integer micro/nano units, `90`-minute freshness window, calibration validity, monotonic sequence, `±12`-pt jump rule. |
| **Centralized Baselines** | `phase3.py` | Training mean, OLS Linear, tuned XGBoost (`depth ∈ {2,4}`), tuned PyTorch MLP (`128-64-32`, Adam) across 4 feature sets & 3 carbon effects. |
| **Federated Training** | `phase4.py` | Flower `1.13.1` + PyTorch `2.7.1`, 8 virtual banks, 1 full-batch SGD step (`lr=0.06`), deterministic dropout, SHA-256 tensor digests. |
| **Permissioned Ledger** | `fabric/` (`network.py`, `src/*.ts`) | Native Windows Hyperledger Fabric `2.5.16` (`Org1MSP` Banks 1–4, `Org2MSP` Banks 5–8, Raft orderer, `greenfed` channel). Salted SHA-256 commitments via transient proposals. |
| **Gradient Screening** | `phase6.py` | Bank ECDSA-P256 signatures, verifier Ed25519 verdict attestations, Euclidean norm `||ΔW||₂ / 0.06`, quorum `≥ 5` timely & accepted, on-chain enforcement. |
| **XAI & Dashboard** | `phase7.py`, `phase7_api.py`, `frontend/` | Exact interventional Shapley values (`M=5`, `2⁵=32` coalitions, `<10⁻⁴ bp` additivity error), FastAPI + React/Tailwind/Recharts 4-view UI. |

---

## 3. Experimental Results (5 Seeds: `42, 7, 13, 21, 99`)

### 3.1 All Models on Clean & Adversarial Data (`effect = -0.8 bp/pt`)

| Model | Test RMSE (bp) Mean ± SD | Test MAE (bp) Mean ± SD | Test MAPE (%) Mean ± SD | Notes |
|---|---:|---:|---:|---|
| Training Mean | `28.82 ± 0.39` | `23.65 ± 0.22` | `28.62 ± 1.24` | Constant baseline |
| Linear Regression (OLS) | `8.69 ± 0.11` | `6.92 ± 0.06` | `7.71 ± 0.15` | Matches `8.0 bp` noise floor |
| XGBoost (`depth` tuned) | `8.79 ± 0.13` | `7.01 ± 0.08` | `7.84 ± 0.15` | Tree baseline |
| Centralized PyTorch MLP | `8.71 ± 0.08` | `6.94 ± 0.05` | `7.76 ± 0.21` | Adam, pooled training |
| FedAvg (Equal, Clean) | `9.87 ± 0.25` | `7.85 ± 0.15` | `9.09 ± 0.37` | 100 rounds, `lr=0.06` |
| FedAvg (Sample, Clean) | `9.87 ± 0.25` | `7.85 ± 0.15` | `9.09 ± 0.37` | Balanced 8 banks |
| Plain FedAvg (2 Noisy) | `30.60 ± 0.66` | `28.89 ± 0.74` | `34.09 ± 0.89` | Unscreened (`+120 bp` error) |
| **GreenFed-XAI Fixed ($\tau = 2.5$, 2 Noisy)** | **`9.84 ± 0.24`** | **`7.83 ± 0.14`** | **`9.06 ± 0.39`** | **100% noisy rejected** |
| GreenFed-XAI Calibrated (2 Noisy) | `14.83 ± 6.80` | `11.93 ± 5.63` | `14.39 ± 7.28` | High seed variance (`34.8` skips) |

*Note on manuscript comparison:* The supplied 3-page manuscript reports percentage RMSE (`0.24%–0.68%`) without specifying target scaling. We publish errors directly in basis points (`bp`) alongside exact MAPE (`~7.7%–9.1%` clean vs. `34.1%` unscreened noisy).

### 3.2 Incremental Value of Verified Carbon Features (PyTorch MLP, 5 Seeds)

| Carbon Effect Setting | Financial Only RMSE (bp) | Financial + Carbon RMSE (bp) | Δ RMSE from Carbon (bp) |
|---|---:|---:|---:|
| `0.0 bp/pt` (Zero carbon signal) | `10.70 ± 0.11` | `10.69 ± 0.09` | `-0.00 bp` |
| `-0.3 bp/pt` (Weak carbon signal) | `11.48 ± 0.24` | `10.71 ± 0.10` | `-0.77 bp` |
| `-0.8 bp/pt` (Default carbon signal) | `16.33 ± 0.66` | `10.93 ± 0.18` | `-5.40 bp` |

### 3.3 Adversarial Screening Across 0, 1, and 2 Noisy Banks (5 Seeds)

| Treatment | Test RMSE (bp) | Attack Acceptance Rate | Clean False-Reject Rate | Skipped Rounds / 100 |
|---|---:|---:|---:|---:|
| `0-plain` / `0-fixed` | `9.87 ± 0.25` | `0.0%` | `0.0%` | `0.0 ± 0.0` |
| `0-calibrated` | `12.80 ± 5.79` | `0.0%` | `20.3% ± 29.2%` | `31.8 ± 44.1` |
| `1-plain` | `17.43 ± 0.45` | `100.0%` | `0.0%` | `0.0 ± 0.0` |
| **`1-fixed` ($\tau = 2.5$)** | **`9.86 ± 0.24`** | **`0.0%`** | **`0.0%`** | **`0.0 ± 0.0`** |
| `2-plain` | `30.60 ± 0.66` | `100.0%` | `0.0%` | `0.0 ± 0.0` |
| **`2-fixed` ($\tau = 2.5$)** | **`9.84 ± 0.24`** | **`0.0%`** | **`0.0%`** | **`0.0 ± 0.0`** |

### 3.4 Exact SHAP Feature Attributions Across 5 Seeds

Computed on the final `2-fixed` screened federated model (`n=60` test bonds/seed):
- **Credit Rating Tier:** `14.69 ± 1.71 bp` mean `|SHAP|`
- **Verified Carbon Score:** `9.99 ± 0.56 bp` mean `|SHAP|` (Ranked #2 overall)
- **Years to Maturity:** `6.08 ± 0.43 bp` mean `|SHAP|`
- **ESG Controversies:** `5.38 ± 0.40 bp` mean `|SHAP|`
- **Coupon Rate (%):** `3.26 ± 0.78 bp` mean `|SHAP|`
- **Paired counterfactual (`carbon_score` `20 → 80`):** **`-39.25 ± 1.16 bp`** predicted spread change.

### 3.5 Fabric Audit Trail Latency & Storage Overhead

- **Latency & Throughput:** `7.03 s` (local `2-fixed`) vs. `61.86 s` (Fabric `fabric-2-fixed`) for 100 rounds → **`548.2 ms`** mean ledger commit overhead per round (**`1.82` round-commits/s**).
- **Payload Footprint:** `32 bytes` SHA-256 commitment digest vs. `589 bytes` canonical reading JSON, `792 bytes` explanation JSON, and `4,624.7 bytes` mean (`4,627.0 bytes` p95) signed Phase 6 round verdict.
- **Storage Footprint:** `fabric/network` persisted directory uses `140,047,251 bytes` (`133.56 MiB` across `304` files; `peer1` ledger `4.14 MB`, `peer2` ledger `4.11 MB`, MSP crypto `84.9 KB`); Phase 5 private evidence folder uses `389,912 bytes` (`25` files); Phase 6 `fabric-2-fixed` run folder uses `730,395 bytes` (`8` files).

---

## 4. Limitations, Trust Boundaries & Honest Negatives

1. **Synthetic data only:** Recovering the `-0.8 bp/pt` synthetic carbon effect tests pipeline fidelity and provides **no empirical market evidence** of a real-world greenium.
2. **Steady sensor bias:** Cryptographic signatures authenticate device identity and jump rules catch sudden anomalies, but consistent `+20%` miscalibration from hour 0 passes all checks (`-9.70 ± 0.63` carbon score bias).
3. **Off-chain tensor verification:** Raw weights (`float32` tensors) are verified by an authorized off-chain verifier rather than inside Fabric chaincode to avoid ledger bloat and raw gradient disclosure.
4. **Calibrated threshold fragility:** Pilot-checkpoint 99th-percentile cutoffs (`~0.81`) can under-estimate early-round gradient norms on new seeds, causing high false-rejection rates and skipped rounds unless a safety margin is added.

