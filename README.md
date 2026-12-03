<div align="center">

![GreenFed-XAI Hero Banner](docs/images/hero-banner.jpg)

# GreenFed-XAI

### Blockchain-Verified Federated Learning & Explainable AI for ESG-Driven Green Bond Yield Spread Prediction

[![Python 3.12.10](https://img.shields.io/badge/Python-3.12.10%20Portable-3776AB?logo=python&logoColor=white)](runtime/python.exe)
[![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white)](requirements-phase3.txt)
[![Flower 1.13.1](https://img.shields.io/badge/Flower%20FL-1.13.1-0ea5e9)](requirements-phase4.txt)
[![Hyperledger Fabric 2.5.16](https://img.shields.io/badge/Hyperledger%20Fabric-2.5.16%20Raft-10b981)](fabric/network.py)
[![React + TypeScript](https://img.shields.io/badge/Frontend-React%2019%20%2B%20Tailwind%20v4-06b6d4)](frontend/package.json)
[![SHAP Exact](https://img.shields.io/badge/XAI-Exact%20Shapley%20(%3C1e--4%20bp)-8b5cf6)](phase7.py)
[![Tests Passing](https://img.shields.io/badge/Tests-28%20%2F%2028%20Passing-16a34a)](test_phase9.py)

*Predict green bond yield spreads across eight private bank portfolios without pooling raw data — backed by Ed25519-signed IoT carbon readings, gradient-norm update screening, exact Shapley attributions, and Hyperledger Fabric commitments.*

[Quickstart](#-quickstart-zero-to-dashboard-in-2-minutes) ·
[How It Works](#-what-is-greenfed-xai-plain-english-guide) ·
[Flowcharts](#-implementation-flowcharts) ·
[9 Phases](#-deep-dive-phases-19) ·
[5-Seed Results](#-experimental-results-5-seeds) ·
[Dashboard](#-phase-7--interactive-dashboard-guide) ·
[CLI Reference](#-cli--launcher-reference) ·
[Troubleshooting](#-troubleshooting--faq)

</div>

---

## Table of Contents

1. [What Is GreenFed-XAI? (Plain-English Guide)](#-what-is-greenfed-xai-plain-english-guide)
2. [System Architecture Overview](#-system-architecture-overview)
3. [Implementation Flowcharts](#-implementation-flowcharts)
4. [Quickstart: Zero to Dashboard in 2 Minutes](#-quickstart-zero-to-dashboard-in-2-minutes)
5. [Repository Layout & File Reference](#-repository-layout--file-reference)
6. [Data Dictionary & Simulation Design](#-data-dictionary--simulation-design)
7. [Deep Dive: Phases 1–9](#-deep-dive-phases-19)
   - [Phase 1 · Synthetic Portfolios & Linear Baseline](#phase-1--synthetic-portfolios--linear-baseline)
   - [Phase 2 · Ed25519 Sensor Registry & Environmental Oracle](#phase-2--ed25519-sensor-registry--environmental-oracle)
   - [Phase 3 · Centralized Model Baselines & Carbon Sensitivity](#phase-3--centralized-model-baselines--carbon-sensitivity)
   - [Phase 4 · Eight-Bank Federated Learning with Flower](#phase-4--eight-bank-federated-learning-with-flower)
   - [Phase 5 · Permissioned Hyperledger Fabric Audit Trail](#phase-5--permissioned-hyperledger-fabric-audit-trail)
   - [Phase 6 · Adversarial Gradient Screening & On-Chain Enforcement](#phase-6--adversarial-gradient-screening--on-chain-enforcement)
   - [Phase 7 · Exact SHAP Explanations & Interactive Dashboard](#phase-7--exact-shap-explanations--interactive-dashboard)
   - [Phase 8 · Five-Seed Reproducibility, Overhead & Plots](#phase-8--five-seed-reproducibility-overhead--plots)
   - [Phase 9 · Packaging, Documentation & Offline Demo Verification](#phase-9--packaging-documentation--offline-demo-verification)
8. [Concrete Cryptographic & Evidence Payloads](#-concrete-cryptographic--evidence-payloads)
9. [Experimental Results (5 Seeds)](#-experimental-results-5-seeds)
10. [Phase 7 · Interactive Dashboard Guide](#-phase-7--interactive-dashboard-guide)
11. [CLI & Launcher Reference](#-cli--launcher-reference)
12. [Trust Boundaries, Limitations & Honest Findings](#-trust-boundaries-limitations--honest-findings)
13. [Testing & Verification Reference](#-testing--verification-reference)
14. [Troubleshooting & FAQ](#-troubleshooting--faq)
15. [Project Documentation & Presentation Deck](#-project-documentation--presentation-deck)

---

## What Is GreenFed-XAI? (Plain-English Guide)

If you have never worked with green bonds, federated learning, blockchain ledgers, or explainable AI before, start here. Every concept in this project maps to a concrete problem in sustainable finance.

### 1. What Is a Green Bond and a "Yield Spread"?
Imagine a solar energy company builds a solar farm and borrows money from investors by issuing a **green bond**. Investors want to know what annual interest return (yield) they should expect compared to a safe benchmark bond (like a government bond) with the same currency and maturity:

- Comparable benchmark bond yield = **`6.00%`**
- Solar green bond yield = **`6.80%`**
- **Yield Spread** (the exact number GreenFed-XAI predicts) = `6.80% − 6.00% = 0.80 percentage points` = **`80 basis points (bp)`** *(1 percentage point = 100 bp)*.
- **Coupon Rate** = the fixed periodic interest rate promised when the bond was structured. It is known *before* the pricing timestamp, so it is a **model input feature**, never derived from the target.

Why does carbon performance matter? If a solar project genuinely operates with low emissions per kilowatt-hour (`kg CO₂e / kWh`), investors face lower transition/regulatory risk and may accept a slightly tighter spread (lower borrowing cost for clean energy).

### 2. Why Can't One Standard Machine Learning Model Solve This?
In practice, banks and regulators face **four distinct barriers**:

| Real-World Problem | What Goes Wrong Without GreenFed-XAI | How GreenFed-XAI Solves It |
|---|---|---|
| **Unverified ESG Data (Greenwashing)** | Self-reported sustainability scores can be stale, replayed from last week, edited in transit, or fabricated. | **Signed IoT Oracle (`oracle.py`)**: Every hourly sensor reading is serialized deterministically, signed with **Ed25519**, and checked for device registration, calibration validity, `≤ 90 min` freshness, monotonic sequence numbers, and `±12`-pt sudden jumps. |
| **Bank Data Silos (Privacy & Competition)** | Eight banks hold proprietary bond portfolios and cannot upload raw client bond tables to a central server. | **Federated Learning (`phase4.py`)**: Using **Flower** and **PyTorch**, each bank trains on its own local partition (`train.csv`) and exchanges only weight updates—never raw bond records. |
| **Corrupted / Adversarial Banks** | If one or two banks submit poisoned updates (e.g., `+120 bp` label corruption), standard FedAvg collapses (`30.60 bp` RMSE). | **Gradient-Norm Screening (`phase6.py`)**: Each bank signs its update hash with ECDSA-P256, an authorized verifier measures `||ΔW||₂ / 0.06`, and **Hyperledger Fabric** enforces quorum (`≥ 5` valid updates) before committing the next global model. |
| **Black-Box AI & Post-Hoc Tampering** | Regulators demand to know *why* a bond got a `118.7 bp` estimate and proof that saved records weren't modified after the fact. | **Exact SHAP + Fabric Ledger (`phase7.py`, `fabric/`)**: Computes exact interventional Shapley attributions (`< 10⁻⁴ bp` gap) and anchors salted SHA-256 commitments on a 2-organization Fabric `2.5.16` channel. |

### 3. The Core Research Question

> *On identical simulated portfolios (`10,000` synthetic solar bonds across `500` projects and `8` virtual banks), how much do verified environmental readings and screened federated model updates change prediction error — and how much execution time and storage does the permissioned audit trail cost?*

---

## System Architecture Overview

![GreenFed-XAI System Architecture](docs/images/system-architecture.jpg)

GreenFed-XAI is built as a **self-contained, 4-layer verifiable system** that runs natively on Windows (`x64`) using a bundled portable Python `3.12.10` runtime, native Hyperledger Fabric `2.5.16` executables, and a compiled React + TypeScript frontend:

1. **Layer 1 · Environmental Evidence & Simulator (`demo.py`, `oracle.py`, `phase2.py`)**
   - Generates `500` solar projects (`P000`–`P499`) and `10,000` bonds (`20` per project), cleanly split `70/15/15` by project so no project overlaps across `train` (`7,000`), `validation` (`1,500`), and `test` (`1,500`).
   - Simulates `48` hourly energy (`kWh`) and emissions (`kg CO₂e`) events per project sensor (`D000`–`D499`), converts them to deterministic integer micro/nano units, signs canonical JSON with Ed25519, and filters anomalies through `Oracle.ingest()`.
2. **Layer 2 · Centralized & Federated ML Engine (`phase3.py`, `phase4.py`, `phase6.py`)**
   - Benchmarks Training Mean, OLS Linear Regression, tuned XGBoost, and a Centralized PyTorch MLP (`128 → 64 → 32 → 1`, ReLU, `0.2` dropout) across `4` feature sets and `3` carbon-effect regimes (`0.0`, `-0.3`, `-0.8 bp/pt`).
   - Runs `100`-round Flower `1.13.1` federated training across `Bank1`–`Bank8`, comparing Equal vs. Sample-Weighted averaging, Balanced vs. Skewed (`12:8:5:4:3:2:1:1`) portfolios, and Plain vs. Fixed (`τ = 2.5`) vs. Calibrated (`99th percentile`) screening under `0`, `1`, or `2` corrupted banks.
3. **Layer 3 · Permissioned Blockchain Audit Layer (`fabric/`)**
   - Runs two peer organizations (`Org1MSP` hosting `Bank1`–`Bank4` on `peer1:17051`, `Org2MSP` hosting `Bank5`–`Bank8` on `peer2:18051`) and an `etcdraft` orderer (`17050`) on channel `greenfed`.
   - Keeps raw sensor payloads, bank partitions, `float32` tensors, and full explanations off-chain while anchoring salted SHA-256 commitments (`greenfed/receipt/v1`), Ed25519 verifier verdicts, and quorum rules on-chain in TypeScript chaincode.
4. **Layer 4 · Explainable AI & Interactive Studio (`phase7.py`, `phase7_api.py`, `frontend/`)**
   - Evaluates exact interventional Shapley values across all `2⁵ = 32` feature subsets over a frozen 100-bond training background (`greenfed/shap-bg/v1/seed-42/n-100`).
   - Exposes a FastAPI backend + 4-view React/Tailwind/Recharts dashboard (`http://127.0.0.1:8765`) for single-bond tracing, counterfactual What-If simulation, cross-model benchmarking, 100-round norm monitoring, and interactive Fabric tamper testing.

---

## Implementation Flowcharts

### 1. End-to-End Pipeline Across Phases 1–9

```mermaid
flowchart TD
    P1["Phase 1: demo.py\nGenerate 500 solar projects & 10,000 bonds\nProject-grouped 70/15/15 split\nQR Linear baseline in bp"]
    P2["Phase 2: oracle.py + phase2.py\nSign 48h IoT payloads (Ed25519)\nCheck signature, calibration, 90m age, ±12 jump\nJoin bonds to eligible carbon scores"]
    P3["Phase 3: phase3.py\nCentralized Baselines: Mean, OLS, XGBoost, PyTorch MLP\nCompare 4 feature sets x 3 carbon effects (0, -0.3, -0.8)"]
    P4["Phase 4: phase4.py\nPartition into 8 virtual banks (balanced & skewed)\nFlower FedAvg x 100 rounds (equal & sample)\nDeterministic SHA-256 .npz checkpoints"]
    P5["Phase 5: fabric/network.py + gateway.ts\nStart Fabric 2.5.16 (Org1MSP, Org2MSP, Raft)\nRegister 8 banks + anchor 11 salted commitments\nVerify peer parity & tamper rejection"]
    P6["Phase 6: phase6.py + screen.ts\nInject 0, 1, or 2 noisy banks (+120 bp label error)\nVerify bank sigs & norm ||dW||/0.06 <= tau\nEnforce quorum >= 5 on-chain"]
    P7["Phase 7: phase7.py + phase7_api.py + frontend/\nExact Shapley on final FL model (<1e-4 bp gap)\nFastAPI REST + 4-view React/Tailwind Dashboard\nLive What-If & Fabric Tamper Verifier"]
    P8["Phase 8: phase8.py\nReproduce frozen config across 5 seeds (42,7,13,21,99)\nMeasure latency, throughput & ledger storage\nArchive CSVs & SVG plots"]
    P9["Phase 9: phase9.py + docs/\nVerify clean smoke demo & offline archived demo\nGenerate SHA-256 release manifest\nProject Report, Slides, Setup & Viva Guides"]

    P1 --> P2
    P2 --> P3
    P2 --> P4
    P4 --> P5
    P4 --> P6
    P5 --> P6
    P6 --> P7
    P3 --> P7
    P5 --> P7
    P6 --> P8
    P3 --> P8
    P7 --> P8
    P8 --> P9
```

### 2. Single-Bond Prediction & Cryptographic Provenance Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Sensor as Solar IoT Sensor (D009)
    participant Oracle as Environmental Oracle
    participant Banks as 8 Virtual Banks (Flower)
    participant Verifier as Screening Verifier
    participant Fabric as Hyperledger Fabric (greenfed)
    participant XAI as Exact SHAP Engine & UI

    Sensor->>Oracle: Canonical JSON + Ed25519 signature (seq #36)
    Oracle->>Oracle: Verify pubkey, calibration window, age <= 90m, |jump| <= 12
    Oracle-->>Fabric: Anchor salted SHA-256 reading commitment (Org1MSP)
    Banks->>Verifier: Local SGD weight update + ECDSA-P256 statement + digest
    Verifier->>Verifier: Check signature, tensor digest & norm ||dW||/0.06 <= 2.5
    Verifier->>Fabric: Submit signed verdict envelope (quorum >= 5 required)
    Fabric-->>Banks: Commit next global model_hash (Block #N)
    XAI->>Fabric: Fetch anchored receipts & commitments
    XAI->>XAI: Compute exact Shapley over 32 feature coalitions (M=5)
    XAI-->>XAI: Assert |base + sum(SHAP) - pred_bp| <= 1.0 bp (< 1e-4 bp)
```

### 3. Oracle & Screening Gate Decision Trees

```mermaid
flowchart LR
    subgraph Oracle["Oracle Event Gate (oracle.py)"]
        O1["Incoming Signed Event"] --> O2{"Registered device &\nvalid Ed25519 sig?"}
        O2 -- No --> OR1["Reject: unknown_identity / bad_signature"]
        O2 -- Yes --> O3{"0 <= age <= 90 min\n& calibration valid?"}
        O3 -- No --> OR2["Reject: stale / future / expired"]
        O3 -- Yes --> O4{"Monotonic seq\n& |score delta| <= 12?"}
        O4 -- No --> OR3["Reject: replay / sudden_jump"]
        O4 -- Yes --> OA["Accept & index by timestamp"]
    end

    subgraph Screen["Federated Update Gate (phase6.py + screen.ts)"]
        S1["Bank Update (Round r)"] --> S2{"Arrival <= 60s\n& not duplicate?"}
        S2 -- No --> SR1["Reject: late / duplicate"]
        S2 -- Yes --> S3{"Valid ECDSA sig,\nsource_hash & digest?"}
        S3 -- No --> SR2["Reject: signature / stale / digest"]
        S3 -- Yes --> S4{"Gradient norm\n<= threshold tau?"}
        S4 -- No --> SR3["Reject: norm exceeded"]
        S4 -- Yes --> S5{"Submitted >= 5 &\nAccepted >= 5?"}
        S5 -- No --> SR4["Skip round: keep previous checkpoint"]
        S5 -- Yes --> SA["Aggregate accepted banks & commit to Fabric"]
    end
```

### 4. Hyperledger Fabric Loopback Network Topology (`fabric/network.py`)

```mermaid
flowchart TB
    Gateway["TypeScript Fabric Gateway\n(gateway.ts / screen-gateway.ts)"]
    Orderer["Raft Orderer\norderer.greenfed\n127.0.0.1:17050 (TLS 17055)"]

    subgraph Org1["Org1MSP (Banks 1-4)"]
        Peer1["peer1 (peer0.org1.greenfed)\n127.0.0.1:17051"]
        CC1["Chaincode Dev Mode\naudit + screen (17052)"]
        LDB1["LevelDB + Implicit Private Data"]
        Peer1 --- CC1
        Peer1 --- LDB1
    end

    subgraph Org2["Org2MSP (Banks 5-8)"]
        Peer2["peer2 (peer0.org2.greenfed)\n127.0.0.1:18051"]
        CC2["Chaincode Dev Mode\naudit + screen (18052)"]
        LDB2["LevelDB + Implicit Private Data"]
        Peer2 --- CC2
        Peer2 --- LDB2
    end

    Gateway -- "Transient proposals & queries" --> Peer1
    Gateway -- "Transient proposals & queries" --> Peer2
    Gateway -- "Signed tx submission" --> Orderer
    Orderer -- "Ordered blocks (greenfed)" --> Peer1
    Orderer -- "Ordered blocks (greenfed)" --> Peer2
```

---

## Quickstart: Zero to Dashboard in 2 Minutes

You do **not** need Docker, WSL2, or a global Python environment to run this project on Windows. Everything required is already inside `runtime\`, `fabric\`, and `frontend\dist\`.

### Option A · Launch the Interactive Dashboard Immediately

Double-click **`run-phase7.bat`** in File Explorer, or run from PowerShell in `d:\greenfed-xai`:

```powershell
.\run-phase7.bat
```

Or launch the API server directly:

```powershell
.\runtime\python.exe -B phase7_api.py --port 8765
```

Then open **[http://127.0.0.1:8765](http://127.0.0.1:8765)** in Chrome, Edge, or Firefox.

### Option B · Run the Complete Automated Test Suite (28 Tests)

```powershell
.\runtime\python.exe -B -m unittest discover -s . -p "test_*.py" -v
```

### Option C · Verify Offline Submission Package & Smoke Reproduction

```powershell
.\run-phase9.bat
```

This runs a fresh smoke simulation, verifies all 11 archived Phase 5 commitments and 100 Phase 6 Fabric rounds offline (without starting live peer processes), checks all 18 deliverables, and writes `runs\phase9\manifest.json`.

### Option D · Edit & Rebuild the React Frontend (Optional)

If you modify TypeScript/React components under `frontend\src\`, use **`npm.cmd`** in PowerShell:

```powershell
Set-Location frontend
npm.cmd install        # only needed if node_modules was removed
npm.cmd run build      # runs tsc -b && vite build -> frontend/dist/
```

For hot-reloading frontend development alongside the FastAPI backend:

```powershell
# Terminal 1 (from d:\greenfed-xai)
.\runtime\python.exe -B phase7_api.py --port 8765

# Terminal 2 (from d:\greenfed-xai\frontend)
npm.cmd run dev        # opens Vite dev server on :5173 with /api proxied to :8765
```

---

## Repository Layout & File Reference

```text
d:\greenfed-xai\
├── demo.py                     # Phase 1: Synthetic solar bond simulator, splits, and QR OLS baseline
├── oracle.py                   # Phase 2: Ed25519 signature verifier, freshness, calibration & ±12 jump gate
├── phase2.py                   # Phase 2: Generates 48h signed evidence & joins bonds to eligible readings
├── phase3.py                   # Phase 3: Centralized Mean, Linear, XGBoost, and PyTorch MLP baselines
├── phase4.py                   # Phase 4: 8-bank Flower FedAvg engine with deterministic .npz checkpoints
├── phase6.py                   # Phase 6: Gradient-norm screening (plain/fixed/calibrated) + Fabric integration
├── phase7.py                   # Phase 7: Exact Shapley engine (M=5), bond trace provenance & tamper checker
├── phase7_api.py               # Phase 7: FastAPI REST server + static SPA host (default port 8765)
├── phase8.py                   # Phase 8: 5-seed evaluation (42,7,13,21,99), overhead metrics & SVG plots
├── phase9.py                   # Phase 9: Smoke reproduction, offline archived verification & release manifest
│
├── run-phase1.bat              # Phase 1 Windows launcher
├── run-phase2.bat              # Phase 2 Windows launcher
├── run-phase3.bat              # Phase 3 Windows launcher
├── run-phase4.bat              # Phase 4 Windows launcher
├── run-phase5.bat              # Phase 5 Windows launcher (starts Fabric 2.5.16, runs audit & stops peers)
├── run-phase6.bat              # Phase 6 Windows launcher
├── run-phase7.bat              # Phase 7 Windows launcher (opens browser & starts FastAPI on :8765)
├── run-phase8.bat              # Phase 8 Windows launcher
├── run-phase9.bat              # Phase 9 Windows launcher (strict manifest & offline verification)
│
├── test_demo.py                # Unit tests for Phase 1 (4 tests)
├── test_oracle.py              # Unit tests for Phase 2 oracle & bias checks (9 tests)
├── test_phase3.py              # Unit tests for Phase 3 baselines & metrics (4 tests)
├── test_phase4.py              # Unit tests for Phase 4 Flower aggregation & restarts (3 tests)
├── test_phase6.py              # Unit tests for Phase 6 norm bounds, signatures & quorum (3 tests)
├── test_phase7.py              # Unit tests for Phase 7 SHAP parity, additivity & tamper API (3 tests)
├── test_phase8.py              # Unit tests for Phase 8 smoke 2-seed aggregation & SVG plots (1 test)
├── test_phase9.py              # Unit tests for Phase 9 offline verification & manifest (1 test)
│
├── requirements-phase3.txt     # Pinned ML/crypto packages (torch==2.7.1, xgboost==3.0.2, numpy==2.2.6)
├── requirements-phase4.txt     # Pinned FL packages (flwr==1.13.1, cryptography==42.0.8)
├── paper-size-summary.json     # Archived Phase 1 full-dataset summary snapshot
│
├── fabric/                     # Hyperledger Fabric 2.5.16 native Windows implementation
│   ├── bin/                    # cryptogen.exe, configtxgen.exe, orderer.exe, peer.exe
│   ├── config/                 # core.yaml, orderer.yaml
│   ├── network.py              # Provisions & runs Org1MSP, Org2MSP, Raft orderer, --verify, --screen
│   ├── evidence.py             # Prepares Phase 5 private readings, round-100 tensors & linear explanation
│   ├── package.json            # Node.js 24 TypeScript Fabric Gateway & Shim dependencies
│   ├── src/
│   │   ├── common.ts           # Canonical JSON & salted SHA-256 commitment ("greenfed/receipt/v1")
│   │   ├── contract.ts         # Phase 5 audit chaincode (registerBank, anchor, get)
│   │   ├── gateway.ts          # Phase 5 Fabric Gateway client, negative tests & tamper verification
│   │   ├── screen.ts           # Phase 6 screening chaincode (verifier sig, bank sigs, quorum >= 5)
│   │   └── screen-gateway.ts   # Phase 6 stdio JSON-RPC bridge invoked by phase6.py
│   └── network/                # Persisted LevelDB peer ledgers, Raft config & MSP crypto (~133.56 MiB)
│
├── frontend/                   # Phase 7 Web Dashboard (React 19 + TypeScript + Vite 6 + Tailwind v4)
│   ├── package.json
│   ├── vite.config.ts
│   ├── dist/                   # Pre-built production HTML/CSS/JS bundle served by phase7_api.py
│   └── src/
│       ├── App.tsx             # Responsive shell, mobile drawer, theme toggle, 4-view navigation
│       ├── api.ts              # Typed REST client
│       ├── types.ts            # Shared TypeScript interfaces
│       └── components/
│           ├── ui.tsx          # Card, Badge, StatTile & Copyable HashPill components
│           ├── BondTraceView.tsx     # View 1: Bond Explorer, Provenance, SHAP Waterfall & What-If
│           ├── BenchmarksView.tsx    # View 2: Cross-Model, Global SHAP, Bank & 5-Seed Overhead
│           ├── ScreeningView.tsx     # View 3: 100-Round Norm Plot & Screening Matrix
│           └── AuditView.tsx         # View 4: Commitment Editor, Tamper Simulator & Ledger Explorer
│
├── docs/                       # Phase 9 Documentation, Visuals & Presentation Materials
│   ├── images/                 # Hero banner, architecture diagram, dashboard mockup & Phase 8 SVG plots
│   ├── SETUP_AND_REPRODUCIBILITY.md
│   ├── PROJECT_REPORT.md
│   ├── SLIDES.md
│   ├── slides.html
│   └── VIVA_NOTES.md
│
├── runtime/                    # Portable Windows Python 3.12.10 + isolated phase3_lib/phase4_lib/phase7_lib
└── runs/                       # Reproducible digest-keyed outputs for Phases 1–9
```

---

## Data Dictionary & Simulation Design

Each project (`P000`–`P499`) models one solar electricity-generation issuer owned by one virtual bank (`Bank1`–`Bank8`, assigned round-robin in `paper-size`). Splits are frozen at the **project level** (`70%` train, `15%` validation, `15%` test) so multiple bonds from the same solar issuer never leak across train and test.

| Profile | Projects | Bonds / Project | Total Bonds | Split Counts (`train / val / test`) | Virtual Banks | Hourly Events / Device |
|---|---:|---:|---:|---|---:|---:|
| `smoke` | 20 | 5 | 100 | 70 / 15 / 15 | 2 (8 in Phase 4+) | 48 |
| `paper-size` | 500 | 20 | 10,000 | 7,000 / 1,500 / 1,500 | 8 | 48 |

### Schema & Units

| Column / Field | Type / Range | Meaning |
|---|---|---|
| `bond_id` | `P009-B00` | Unique synthetic bond identifier (`Project-BondIndex`). |
| `project_id`, `device_id` | `P009`, `D009` | Solar project ID and its paired IoT smart-meter ID. |
| `bank_id`, `split` | `Bank1`–`Bank8`, `train`/`validation`/`test` | Virtual bank portfolio and frozen partition assignment. |
| `prediction_utc`, `time_utc`, `sequence` | UTC ISO-8601, `0..47` | Pricing instant (30 min after hourly sensor reading) and zero-based monotonic counter. |
| `energy_micro_kwh`, `emissions_micro_kg` | signed `int64` (`× 10⁶`) | Fixed-point micro-kWh and micro-kgCO₂e avoiding cross-platform float drift before signing. |
| `intensity_nano` | `int64` (`nano-kgCO2e/kWh`) | `round(emissions * 10⁹ / energy)`. Baseline reference intensity is `0.50 kg CO₂e/kWh` (`500,000,000 nano`). |
| `rating_tier` | integer `0..4` | **Feature 1:** Ordinal credit risk (`0` = lowest credit risk, `4` = highest credit risk). |
| `years_to_maturity` | integer `2..20` | **Feature 2:** Remaining bond tenor in years. |
| `coupon_pct` | float (`%`) | **Feature 3:** Previously fixed coupon (`3.0 + 0.35·rating_tier + U(-0.5, 0.5)`). |
| `carbon_score` | float (`0..100`) | **Feature 4:** `100 × (1 − intensity / 0.50)`. Higher means lower carbon intensity. |
| `controversies` | integer `0..3` | **Feature 5:** Historical ESG controversy count. |
| `benchmark_pct`, `bond_yield_pct` | float (`%`) | Matched-tenor benchmark (`3.6 + 0.03·tenor`) and synthetic bond yield. |
| **`spread_bp`** | **float (`bp`)** | **Prediction Target:** `100 × (bond_yield_pct − benchmark_pct)`. |

### Ground-Truth Label Formula & Noise Separation

For clean latent carbon trajectory $S_{p,t} = \text{base}_p + 4\sin(\pi t / 12) + \eta_{p,t}$, the synthetic label in basis points is:

$$\text{spread\_bp} = 85 + 16\cdot\text{rating\_tier} + 1.4\cdot\text{years\_to\_maturity} + 6\cdot\text{controversies} + \beta_{\text{carbon}}\cdot S_{p,t} + 3\sin\!\left(\frac{\pi t}{12}\right) + \varepsilon,\quad \varepsilon \sim \mathcal{N}(0, 8^2)$$

- **Three Controlled Carbon Regimes (`--effect`)**: `-0.8 bp/pt` (default), `-0.3 bp/pt` (weak), and `0.0 bp/pt` (zero-signal negative control).
- **Sensor Error Isolation**: Relative hourly noise (`SD = 5%`) and steady `+20%` upward intensity bias (`25/500` devices) are applied solely to observed readings *after* `spread_bp` is generated, preventing measurement errors from altering ground-truth labels.

---

## Deep Dive: Phases 1–9

### Phase 1 · Synthetic Portfolios & Linear Baseline
- **Files:** `demo.py`, `test_demo.py`, `run-phase1.bat`
- Builds the seeded simulator (`--profile smoke` or `paper-size`), verifies `spread_bp(6.80, 6.00) == 80.0`, fits an OLS linear model via Modified Gram-Schmidt QR decomposition, and outputs a self-verifying `trace.json` under `runs/<profile>-<seed>-<digest>/`.

### Phase 2 · Ed25519 Sensor Registry & Environmental Oracle
- **Files:** `oracle.py`, `phase2.py`, `test_oracle.py`, `run-phase2.bat`
- Derives reproducible Ed25519 device keypairs (`greenfed/fixture/v1/{seed}/{device}`), writes `registry.json`, signs all `48` hourly events per device (`24,000` events in `paper-size`), and evaluates them in strict UTC receipt order.
- **Validation Rules:**
  - Checks schema (`greenfed.reading.v1`), units (`micro-kWh,micro-kgCO2e,nano-kgCO2e/kWh`), registered device-project binding, Ed25519 signature, calibration interval (`valid_from ≤ received < valid_until`), positive energy, non-negative emissions, exact derived `intensity_nano`, score range `0..100`, and age `0..90 minutes`.
  - Rejects duplicate/replayed sequences, non-monotonic timestamps, and sudden score jumps `> 12` points while preserving the last accepted state.

### Phase 3 · Centralized Model Baselines & Carbon Sensitivity
- **Files:** `phase3.py`, `test_phase3.py`, `run-phase3.bat`
- Consumes Phase 2 `bonds.csv` and compares **Training Mean**, **Linear Regression**, **XGBoost** (`max_depth ∈ {2, 4}`), and **Centralized PyTorch MLP** (`128-64-32-1`, ReLU, `0.2` dropout, Adam `lr = 0.001`, epoch `∈ {10, 25, 50}`) across four feature sets (`financial`, `financial_carbon`, `financial_controversies`, `all_five`).
- Fills unavailable verified carbon scores using the training-split median (`51.1965` at seed 42) and records MAPE over eligible bonds (`|spread_bp| ≥ 1 bp`).

### Phase 4 · Eight-Bank Federated Learning with Flower
- **Files:** `phase4.py`, `test_phase4.py`, `run-phase4.bat`
- Allocates whole projects to `Bank1`–`Bank8` using **Balanced** (`[1]*8`) and **Skewed** (`[12, 8, 5, 4, 3, 2, 1, 1]`) layouts.
- Uses Flower `1.13.1` (`FitIns`, `ndarrays_to_parameters`, `aggregate`) with fixed public scaling (`CENTER=[2, 11, 3.7, 50, 1.5]`, `SCALE=[1.5, 6, 0.8, 20, 1.2]`, `TARGET_CENTER=100`, `TARGET_SCALE=40`), one full-batch local SGD step (`lr = 0.06`), and deterministic per-bank/per-round dropout masks.
- Writes atomic round checkpoints (`round-0000.npz`..`round-0100.npz`) validated by little-endian float32 SHA-256 `model_hash`, guaranteeing idempotent recovery on restart.

### Phase 5 · Permissioned Hyperledger Fabric Audit Trail
- **Files:** `fabric/network.py`, `fabric/evidence.py`, `fabric/src/contract.ts`, `fabric/src/gateway.ts`, `run-phase5.bat`
- Starts a local 2-Org + Raft Hyperledger Fabric `2.5.16` network (`greenfed` channel), enrolls all 8 banks (`User1..4@org1.greenfed` → `Bank1..4`, `User1..4@org2.greenfed` → `Bank5..8`), and anchors 11 salted SHA-256 commitments via transient proposals.
- Queries both `Org1MSP` and `Org2MSP` peers to confirm ledger parity, verifies `altered-reading.json` fails commitment matching, and exercises four negative chaincode checks (`old reading replay`, `invalid signature`, `future observation`, `signed score jump`).

### Phase 6 · Adversarial Gradient Screening & On-Chain Enforcement
- **Files:** `phase6.py`, `fabric/src/screen.ts`, `fabric/src/screen-gateway.ts`, `test_phase6.py`, `run-phase6.bat`
- Corrupts `0`, `1`, or `2` randomly selected banks with persistent `+120 ± 20 bp` training-label noise and compares:
  - `plain` (no norm cutoff)
  - `fixed` (`τ = 2.5`)
  - `calibrated` (99th percentile of 40 clean validation gradients across pilot checkpoints `0, 25, 50, 75, 99`)
- Requires at least `5` timely submissions (`≤ 60,000 ms`) and `5` accepted updates per round (`quorum(submitted, accepted)`).
- For `fabric-2-fixed`, the `screen` chaincode enforces verifier Ed25519 signatures, all 8 bank ECDSA-P256 signatures, source-hash bindings, and quorum on-chain before committing the next global checkpoint hash.

### Phase 7 · Exact SHAP Explanations & Interactive Dashboard
- **Files:** `phase7.py`, `phase7_api.py`, `test_phase7.py`, `run-phase7.bat`, `frontend/`
- Because the model has `M = 5` inputs (`2⁵ = 32` feature coalitions), `phase7.exact_shapley()` computes **exact interventional Shapley values** in ~1 ms per bond over a fixed 100-bond training background (`greenfed/shap-bg/v1/seed-42/n-100`).
- Cross-checked against `shap.ExactExplainer` (`shap==0.51.0`) in `test_phase7.py`, achieving `< 10⁻⁴ bp` additivity error (four orders of magnitude below the `1.0 bp` tolerance).

### Phase 8 · Five-Seed Reproducibility, Overhead & Plots
- **Files:** `phase8.py`, `test_phase8.py`, `run-phase8.bat`
- Executes the frozen `paper-size` configuration across **5 seeds (`42, 7, 13, 21, 99`)**, archiving per-seed CSVs, mean ± SD summaries, Fabric timing/byte/storage overhead (`ledger_overhead.json`), and SVG charts under `runs/phase8/paper-size-5seeds/plots/`.

### Phase 9 · Packaging, Documentation & Offline Demo Verification
- **Files:** `phase9.py`, `test_phase9.py`, `run-phase9.bat`, `docs/`
- Reproduces a clean smoke run (`6.80% − 6.00% = 80 bp` + signature + trace replay), verifies all 11 archived Phase 5 commitments and 100 Phase 6 Fabric rounds offline without live peers, writes the SHA-256 release manifest (`runs/phase9/manifest.json`), and provides report, slides, setup, and viva documentation.

---

## Concrete Cryptographic & Evidence Payloads

To make the data lineage concrete, here is the real trace output for reference bond **`P009-B00`** (`runs/phase7/trace-P009-B00-a6503b3fc7e9.json`):

```json
{
  "bond_id": "P009-B00",
  "project_id": "P009",
  "bank_id": "Bank2",
  "inputs": {
    "rating_tier": 2.0,
    "years_to_maturity": 9.0,
    "coupon_pct": 3.9043,
    "carbon_score": 40.3021898,
    "controversies": 3.0
  },
  "model_hash": "e4511190b897b0713ce9902417942062eb25bd9785927d58784cb373c1b905aa",
  "model_round": 100,
  "background_version": "greenfed/shap-bg/v1/seed-42/n-100",
  "base_value_bp": 95.75653076171875,
  "contributions": [
    { "feature": "rating_tier",       "shap_bp":  3.8434 },
    { "feature": "years_to_maturity", "shap_bp": -1.7000 },
    { "feature": "coupon_pct",        "shap_bp":  2.7352 },
    { "feature": "carbon_score",      "shap_bp":  9.3777 },
    { "feature": "controversies",     "shap_bp":  8.7013 }
  ],
  "predicted_bp": 118.71424865722656,
  "additivity_error_bp": 2.3126602172851562e-05,
  "within_tolerance": true,
  "reading_sha256": "1fc29a600a5aeabcfde1e0bf5c39d11f58cbf4bc84905d7b8b9006e93c198224",
  "reading_signature_valid": true
}
```

### How Salted Ledger Commitments Prevent Tampering (`fabric/src/common.ts`)

```text
commitment = SHA-256(
    "greenfed/receipt/v1\0"
    + bank_id + "\0"
    + kind + "\0"               // "device" | "reading" | "update" | "explanation"
    + random_salt_32_bytes
    + canonical_sorted_json_utf8(record)
)
```

- Because `salt` and `record` are passed via Fabric **transient proposal data**, only the 32-byte `commitment`, `bank`, `kind`, and `txid` are persisted in public world state.
- Altering even a single digit (e.g., `energy_micro_kwh + 1`) produces a completely different 256-bit digest, immediately flagged in **View 4 (Fabric Audit & Tamper Verifier)**.

---

## Experimental Results (5 Seeds)

All metrics below come directly from `runs/phase8/paper-size-5seeds/summary.json` (`seeds = [42, 7, 13, 21, 99]`, `1,500` held-out test bonds per seed, `100` FL rounds).

### 1. Held-Out Accuracy Across Models (`effect = -0.8 bp/pt`)

![5-Seed Model Comparison](docs/images/model-comparison-5seed.svg)

| Model | Test RMSE (bp) Mean ± SD | Test MAE (bp) Mean ± SD | Test MAPE (%) Mean ± SD | Notes |
|---|---:|---:|---:|---|
| Training Mean | `28.82 ± 0.39` | `23.65 ± 0.22` | `28.62 ± 1.24%` | Constant baseline |
| Linear Regression (OLS) | `8.69 ± 0.11` | `6.92 ± 0.06` | `7.71 ± 0.15%` | Matches `8.0 bp` noise floor |
| XGBoost (`depth ∈ {2,4}`) | `8.79 ± 0.13` | `7.01 ± 0.08` | `7.84 ± 0.15%` | Histogram GBDT |
| Centralized PyTorch MLP | `8.71 ± 0.08` | `6.94 ± 0.05` | `7.76 ± 0.21%` | Adam, pooled training |
| FedAvg (Equal, Clean) | `9.87 ± 0.25` | `7.85 ± 0.15` | `9.09 ± 0.37%` | 100 rounds, 1 SGD step/round |
| FedAvg (Sample, Clean) | `9.87 ± 0.25` | `7.85 ± 0.15` | `9.09 ± 0.37%` | Balanced 8 banks |
| Plain FedAvg (2 Noisy Banks) | `30.60 ± 0.66` | `28.89 ± 0.74` | `34.09 ± 0.89%` | Unscreened (`+120 bp` corruption) |
| **GreenFed-XAI Fixed (`τ = 2.5`, 2 Noisy)** | **`9.84 ± 0.24`** | **`7.83 ± 0.14`** | **`9.06 ± 0.39%`** | **67.8% RMSE drop vs. unscreened** |
| GreenFed-XAI Calibrated (2 Noisy) | `14.83 ± 6.80` | `11.93 ± 5.63` | `14.39 ± 7.28%` | Tight cutoff skips rounds on 2 seeds |

### 2. Adversarial Screening Matrix (`0`, `1`, and `2` Noisy Banks)

![5-Seed Screening Resilience](docs/images/screening-resilience-5seed.svg)

| Treatment | Test RMSE (bp) | Attack Acceptance Rate | Clean False-Reject Rate | Skipped Rounds / 100 |
|---|---:|---:|---:|---:|
| `0-plain` / `0-fixed` | `9.87 ± 0.25` | `0.0%` | `0.0%` | `0.0 ± 0.0` |
| `0-calibrated` | `12.80 ± 5.79` | `0.0%` | `20.3% ± 29.2%` | `31.8 ± 44.1` |
| `1-plain` | `17.43 ± 0.45` | `100.0%` | `0.0%` | `0.0 ± 0.0` |
| **`1-fixed` (`τ = 2.5`)** | **`9.86 ± 0.24`** | **`0.0%`** | **`0.0%`** | **`0.0 ± 0.0`** |
| `2-plain` | `30.60 ± 0.66` | `100.0%` | `0.0%` | `0.0 ± 0.0` |
| **`2-fixed` (`τ = 2.5`)** | **`9.84 ± 0.24`** | **`0.0%`** | **`0.0%`** | **`0.0 ± 0.0`** |

### 3. Carbon Feature Value, Raw vs. Validated Oracle & SHAP Stability

![5-Seed Global SHAP](docs/images/shap-across-seeds.svg)

- **Incremental Value of Verified Carbon (PyTorch MLP, 5 seeds):**
  - `0.0 bp/pt`: Financial Only `10.70 ± 0.11 bp` vs. Financial + Carbon `10.69 ± 0.09 bp` (`Δ ≈ 0.00 bp`).
  - `-0.3 bp/pt`: Financial Only `11.48 ± 0.24 bp` vs. Financial + Carbon `10.71 ± 0.10 bp` (**`Δ = −0.77 bp`**).
  - `-0.8 bp/pt`: Financial Only `16.33 ± 0.66 bp` vs. Financial + Carbon `10.93 ± 0.18 bp` (**`Δ = −5.40 bp`**).
- **Raw vs. Oracle-Validated Observations (5 seeds):**
  - Coverage `99.87% ± 0.07%` (`13.0 ± 6.6` missing bonds / `10,000`), `144.8 ± 18.8` sudden-jump events blocked.
  - Raw OLS RMSE `8.67 ± 0.09 bp` vs. Validated-all OLS RMSE `8.69 ± 0.11 bp`.
- **Global Exact SHAP Ranking (5 seeds):**
  1. **Credit Rating Tier:** `14.69 ± 1.71 bp`
  2. **Verified Carbon Score:** `9.99 ± 0.56 bp`
  3. **Years to Maturity:** `6.08 ± 0.43 bp`
  4. **ESG Controversies:** `5.38 ± 0.40 bp`
  5. **Coupon Rate (%):** `3.26 ± 0.78 bp`
- **Counterfactual Carbon Shift (`20 → 80`):** Raising carbon score by `+60` points shifts predicted spread by **`−39.25 ± 1.16 bp`**.

### 4. Hyperledger Fabric Latency & Storage Overhead

| Metric | Measured Value | Notes |
|---|---:|---|
| 100-Round Runtime (Local `2-fixed`) | **`7.03 s`** | In-memory Python/Flower |
| 100-Round Runtime (Fabric `fabric-2-fixed`) | **`61.86 s`** | Includes 100 live commit waits |
| Mean Ledger Commit Overhead / Round | **`548.2 ms`** (`1.82 tx/s`) | `(61.86 − 7.03) / 100` |
| On-Chain Digest vs. Canonical Reading | **`32 bytes`** vs. **`589 bytes`** | Salted SHA-256 commitment |
| Phase 6 Signed Round Verdict JSON | **`4,624.7 B`** mean (`4,627.0 B` p95) | `462,470 B` across 100 rounds |
| Persisted `fabric/network` Directory | **`133.56 MiB`** (`140,047,251 B`, `304` files) | `peer1` `4.14 MB`, `peer2` `4.11 MB`, `crypto` `84.9 KB` |

---

## Phase 7 · Interactive Dashboard Guide

![GreenFed-XAI Dashboard Showcase](docs/images/dashboard-showcase.jpg)

Launch with `.\run-phase7.bat` and open **[http://127.0.0.1:8765](http://127.0.0.1:8765)**. The UI supports responsive desktop & mobile navigation, light/dark theme persistence, and four focused views:

| View | Key Interactive Features | Primary Data Sources |
|---|---|---|
| **1. Bond Trace & XAI Studio** | Search/filter 10,000 bonds (`Bank1`–`Bank8`, `split`, `Imputed` filter); 3-step cryptographic lineage; Recharts **Exact SHAP Waterfall**; live 5-slider **What-If Simulator**; **Carbon Sensitivity Curve**; **Save Evidence Bundle** button | `phase2` `bonds.csv`/`evidence.jsonl`, `phase6`/`phase4` checkpoints, `phase5` `receipts.json` |
| **2. Model & Portfolio Benchmarks** | Switch carbon effect (`-0.8`, `-0.3`, `0.0`), feature set, and metric (`RMSE`, `MAE`, `MAPE`); **Global Mean `|SHAP|`**; Financial vs. `+Carbon` delta; `Bank1`–`Bank8` table; **Phase 8 5-Seed & Overhead Summary** | `phase3`, `phase4`, `phase6`, `phase8` `summary.json` |
| **3. FL Screening Monitor** | Inspect all 10 Phase 6 runs; 100-round **Euclidean Gradient Norm** trajectory chart vs. threshold `τ`; 8-bank acceptance/rejection matrix; clickable 10-experiment comparison table | `runs/phase6/<latest>/` (`rounds.csv`, `updates.csv`, `calibration.json`) |
| **4. Fabric Audit & Tamper Verifier** | Inspect all 11 Phase 5 private evidence records; edit any JSON field or click **Simulate Tamper** to test live salted SHA-256 commitment mismatch; view contract negative tests & 100-round Fabric ledger explorer | `runs/phase5/<latest>/`, `runs/phase6/<latest>/fabric-2-fixed/verdicts.jsonl` |

---

## CLI & Launcher Reference

All `.bat` launchers automatically change into `d:\greenfed-xai` and invoke the bundled `runtime\python.exe`.

| Script / Launcher | Key Flags & Defaults | What It Produces |
|---|---|---|
| `demo.py` / `run-phase1.bat` | `--profile {smoke,paper-size}` `--seed 42` `--effect {0,-0.3,-0.8}` | `bonds.csv`, `readings.csv`, `split_manifest.csv`, `summary.json`, `trace.json` |
| `phase2.py` / `run-phase2.bat` | `--profile {smoke,paper-size}` `--seed 42` `--effect -0.8` | `registry.json`, `evidence.jsonl`, joined `bonds.csv`, `trace.json`, `summary.json` |
| `phase3.py` / `run-phase3.bat` | `--profile {smoke,paper-size}` `--all-effects` | `metrics.csv`, `predictions.csv`, `summary.json`, `.pt` & `.ubj` models |
| `phase4.py` / `run-phase4.bat` | `--profile` `--layout {balanced,skewed,both}` `--policy {equal,sample,both}` `--rounds 100` | `portfolios/`, `checkpoints/round-*.npz`, `evaluation-0100/` |
| `fabric/network.py` / `run-phase5.bat` | `--verify <phase5-run-dir>` | `registrations.json`, `receipts.json`, `verification.json`, `endorsement-checks.json` |
| `phase6.py` / `run-phase6.bat` | `--local-only` or `--ledger-run <dir>` | `comparison.csv`, `calibration.json`, `updates.csv`, `rounds.csv`, `verdicts.jsonl`, `final.npz` |
| `phase7.py` / `phase7_api.py` / `run-phase7.bat` | `--host 127.0.0.1` `--port 8765` | `runs/phase7/trace-*.json` + live FastAPI & React dashboard |
| `phase8.py` / `run-phase8.bat` | `--profile {smoke,paper-size}` `--rounds 100` `--seeds 42 7 13 21 99` | `runs/phase8/.../summary.json`, CSVs & SVG charts |
| `phase9.py` / `run-phase9.bat` | `--strict` | Smoke repro, offline verification & `runs/phase9/manifest.json` |

---

## Glossary for First-Time Readers

| Term | Plain-English Meaning in GreenFed-XAI |
|---|---|
| **Basis Point (`bp`)** | One hundredth of one percentage point (`1% = 100 bp`, `0.80% = 80 bp`). Standard unit for bond yield spreads. |
| **Yield Spread** | Bond yield minus a matched-maturity, same-currency benchmark yield (`bond_yield_pct − benchmark_pct`). This is what the model predicts. |
| **Coupon Rate (`coupon_pct`)** | The fixed annual interest rate promised by the bond issuer when the bond was issued; used as an **input feature**. |
| **Carbon Score (`0–100`)** | `100 × (1 − intensity / 0.50)`. A project emitting `0.20 kg CO₂e/kWh` against a `0.50` baseline earns a score of `60`. |
| **Ed25519 Signature** | Fast asymmetric digital signature used by solar IoT devices (`oracle.py`) and the Phase 6 screening verifier. |
| **ECDSA-P256** | Elliptic-curve signature (`deterministic-rfc6979`) tied to each bank's Hyperledger Fabric MSP enrollment certificate. |
| **Federated Averaging (`FedAvg`)** | Training loop where banks train locally on private portfolios and average only weight updates rather than pooling raw data. |
| **Gradient Norm (`||ΔW||₂ / η`)** | Euclidean size of a bank's weight change divided by learning rate (`0.06`). Spikes sharply when a bank's labels are corrupted. |
| **Quorum (`≥ 5`)** | Minimum number of timely (`≤ 60 s`) and norm-accepted banks (`≥ 5` out of `8`) required to advance the global model. |
| **Salted Commitment** | `SHA-256(domain || bank || kind || salt_32B || canonical_json)`. Hides private record contents on-chain while proving immutability. |
| **Exact Shapley / SHAP** | Game-theoretic attribution splitting a prediction (`predicted_bp`) into `base_value_bp + Σ feature contributions` across all `2⁵` subsets. |
| **Raft Orderer (`etcdraft`)** | Hyperledger Fabric ordering service that packages endorsed transactions into immutable blocks on channel `greenfed`. |

---

## Step-by-Step Walkthrough: Inside One Federated Screening Round

To see how Phases 4, 5, and 6 work together in practice, trace **Round 1** of the live Fabric run (`runs/phase6/20261203T085752577419Z/fabric-2-fixed/verdicts.jsonl`):

1. **Global Broadcast:** Bank1 (coordinator) broadcasts initial weights (`source_hash = ce408b01...`).
2. **Local Bank Training:** All 8 virtual banks load only their private `train.csv` partition (`880` rows each for `Bank1`–`Bank6`; `860` rows each for `Bank7`–`Bank8`) and execute one deterministic SGD step (`lr = 0.06`).
3. **Corrupted Portfolio Injection:** In this 2-noisy-bank treatment, `Bank4` and `Bank5` have persistent `+120 bp` (`SD = 20 bp`) synthetic training-label measurement error. The verifier does **not** know which banks are noisy.
4. **Signed Statements:** Each bank computes its updated `model_hash`, binds `(run, bank, round, source, count, digest)`, and signs it with its Fabric ECDSA-P256 enrollment key.
5. **Verifier Norm Inspection (`τ = 2.5`):**
   - `Bank1`: norm `0.6210` → **`accepted`**
   - `Bank2`: norm `0.5717` → **`accepted`**
   - `Bank3`: norm `0.5342` → **`accepted`**
   - `Bank4`: norm `8.0080` → **`rejected (norm > 2.5)`**
   - `Bank5`: norm `7.9421` → **`rejected (norm > 2.5)`**
   - `Bank6`: norm `0.4967` → **`accepted`**
   - `Bank7`: norm `0.5494` → **`accepted`**
   - `Bank8`: norm `0.6598` → **`accepted`**
6. **Quorum & On-Chain Commit:** `8` banks arrived before the `60,000 ms` cutoff (`submitted = 8 ≥ 5`), and `6` passed screening (`accepted = 6 ≥ 5`). The verifier signs the verdict bundle with Ed25519, the Fabric `screen` chaincode validates every bank signature and the quorum on-chain, and commits **Block #173** (`txid = e2211899...`, `next = f67772cd...`).
7. **Deterministic Global Update:** Only after receiving `COMMITTED` status from Fabric does the trainer average `[Bank1, Bank2, Bank3, Bank6, Bank7, Bank8]` into the Round 1 global checkpoint.

---

## Comparison Against Reference Manuscript & Intentional Engineering Choices

The project implements and empirically audits the architecture proposed in Jasleen Kaur's 3-page submission (*"Blockchain-Verified Federated Learning for ESG-Driven Green Bond Pricing: An Explainable AI Approach with IoT-Enabled Carbon Footprint Oracles"*), documenting every difference explicitly:

| Design Dimension | Reference Manuscript | This Implementation (`d:\greenfed-xai`) | Why We Documented This Choice |
|---|---|---|---|
| **Dataset & Generator** | `10,000` bonds, `500` sensors, `8` banks (no dataset/code link supplied) | Seeded synthetic solar generator (`demo.py`, `paper-size`) across 5 seeds | Reproducible splits (`7000/1500/1500`) and three carbon regimes (`0, -0.3, -0.8 bp/pt`) |
| **Error Reporting Units** | Prints `RMSE (%)` (`0.24%–0.68%`) without defining target scaling | Publishes **RMSE and MAE directly in `bp`** (`8.69–30.60 bp`) + **MAPE (%)** | Basis points (`bp`) are unambiguous and unaffected by arbitrary target normalization |
| **Fabric Runtime** | Reports Fabric `2.4` with Raft | Native Windows **Hyperledger Fabric `2.5.16`** with Raft (`fabric/`) | Uses current maintained `2.5.x` LTS binaries on Windows without Docker overhead |
| **On-Chain Weight Storage** | Mentions on-chain weight/explanation verification & `32-byte` digest | Off-chain `.npz` tensors & full explanations; **on-chain salted `32-byte` commitments** + signed verifier attestations | Prevents ledger bloat (`~4.6 KB/round`) and avoids leaking private client gradients on-chain |
| **SHAP Explainer** | SHAP attribution (`carbon_score` ranked #3, `−12 bp` per `+10` pts) | **Exact Shapley** over fixed 100-bond training background (`< 10⁻⁴ bp` gap) | Deterministic, zero sampling variance, verified against `shap.ExactExplainer` |

---

## Developer Guide: Extending GreenFed-XAI

Want to customize the simulation, screening rule, neural network, or dashboard UI?

- **Add or modify an oracle check:** Edit `Oracle.ingest()` in `oracle.py` (e.g., adjust `MAX_AGE = timedelta(minutes=90)` or `MAX_JUMP = 12`) and run `.\runtime\python.exe -B test_oracle.py -v`.
- **Change the neural architecture or hyperparameters:** Edit `network()` in `phase3.py` (shared automatically by `phase4.py`, `phase6.py`, and `phase7.py`).
- **Test a custom screening threshold or seed set:**
  ```powershell
  .\runtime\python.exe -B phase8.py --profile paper-size --seeds 42 7 13 21 99 --rounds 100
  ```
- **Add a new API route or dashboard chart:** Add a FastAPI route in `phase7_api.py`, add its TypeScript interface and fetcher in `frontend/src/types.ts` and `frontend/src/api.ts`, update the component under `frontend/src/components/`, and run `Set-Location frontend; npm.cmd run build`.

---

## Trust Boundaries, Limitations & Honest Findings

1. **Synthetic Data Boundary:** Recovering our embedded `-0.8 bp/pt` carbon effect validates the end-to-end training and SHAP pipeline; it does **not** constitute empirical financial proof of a real-world greenium.
2. **Steady Sensor Bias Passes Cryptographic Checks:** Across 5 seeds, `Oracle` rejected `144.8 ± 18.8` sudden jumps, yet the `5%` (`25/500`) steadily `+20%` upward-biased devices signed valid payloads from hour 0 and survived with **`−9.70 ± 0.63`** carbon-score point error. Signatures authenticate *origin* and *integrity*, not physical sensor calibration.
3. **Off-Chain Verifier Visibility:** While raw bank bond rows never leave each bank's partition, individual `float32` weight updates are inspected by the authorized off-chain verifier before Fabric commits the verdict. Formal differential privacy or secure aggregation would be required to hide individual updates from the verifier.
4. **Calibrated Threshold Sensitivity:** Pilot-checkpoint 99th-percentile cutoffs (`~0.81` on seed 42) rejected legitimate early-epoch gradients on seeds `7` and `21`, skipping `89–90` rounds and raising RMSE (`14.83 ± 6.80 bp` vs. `9.84 ± 0.24 bp` for fixed `τ = 2.5`).

---

## Testing & Verification Reference

Run all tests across all 9 phases with a single command:

```powershell
.\runtime\python.exe -B -m unittest discover -s . -p "test_*.py" -v
```

| Test File | Scope | Count |
|---|---|---:|
| `test_demo.py` | Spread units (`80 bp`), project-level splits, QR fit & trace replay | 4 |
| `test_oracle.py` | Ed25519 binding, duplicate/replay, stale/future, expiry, jump, steady bias | 9 |
| `test_phase3.py` | Feature allowlists, training-median imputation, linear fit, small-spread metrics | 4 |
| `test_phase4.py` | Hand-computed FedAvg parity, corrupt digest rejection, restart idempotency | 3 |
| `test_phase6.py` | Euclidean norm bounds, schema/quorum guards, stale/duplicate/signature checks | 3 |
| `test_phase7.py` | `shap.ExactExplainer` parity, `< 10⁻⁴ bp` additivity, Fabric tamper API | 3 |
| `test_phase8.py` | Multi-seed aggregation, screening resilience check, ledger overhead & SVGs | 1 |
| `test_phase9.py` | Clean smoke reproduction, offline Fabric verification & release manifest | 1 |
| **Total** | **Full End-to-End Repository Coverage** | **28 / 28 OK** |

---

## Troubleshooting & FAQ

- **PowerShell blocks `npm` (`npm.ps1 cannot be loaded because running scripts is disabled`):**
  Always invoke **`npm.cmd`** instead of `npm` inside PowerShell (e.g., `Set-Location frontend; npm.cmd run build`).
- **Port `8765` is occupied by another process:**
  Start the dashboard on another port: `.\runtime\python.exe -B phase7_api.py --port 8888`.
- **Running `.\runtime\python.exe -m unittest test_phase7` fails with `No module named 'test_phase7'`:**
  Because `runtime\python.exe` is an embeddable Windows distribution (`python312._pth`), use `-m unittest discover -s . -p "test_*.py"` or run `.\runtime\python.exe -B test_phase7.py -v`.
- **Rebuilding Fabric TypeScript chaincode/gateways after edits:**
  Run `Set-Location fabric; npm.cmd run build` (requires Node.js `v24+`).
- **Presenting without live Fabric peers:**
  Run `.\run-phase9.bat` to confirm offline verification passes, then run `.\run-phase7.bat`. All 4 dashboard views operate offline against archived runs.

---

## Two-Minute Reviewer Walkthrough (`P009-B00`)

If you want to verify every claim in this repository in two minutes without reading source code first, follow this guided tour:

1. **Launch the Dashboard:** Run `.\run-phase7.bat` and open `http://127.0.0.1:8765`.
2. **Trace One Green Bond (`Bond Trace & XAI Studio`):**
   - Click **`Ref: P009-B00`** in the Bond Explorer (`Bank2`, Rating Tier `2`, Tenor `9y`, Coupon `3.9043%`, Controversies `3`).
   - Verify the **Registered Device (`D009`)** and **Signed Carbon Reading**: Ed25519 signature valid, freshness age `30 min`, `reading_sha256` matches canonical payload, yielding verified `carbon_score = 40.30`.
   - Inspect the **Exact SHAP Waterfall**: `base_value_bp` (`95.76 bp`) plus all 5 Shapley contributions equals `predicted_bp` (`118.71 bp`) with an additivity gap of `2.31e-5 bp` (tolerance `≤ 1.0 bp`).
   - Drag the **Verified Carbon Score** slider from `40.3` to `80.0` in the **What-If Simulator** to observe live counterfactual repricing (`Carbon Sensitivity Curve`).
3. **Inspect Cross-Model & 5-Seed Benchmarks (`Model Benchmarks`):**
   - Toggle between `-0.8`, `-0.3`, and `0.0 bp/pt` carbon effects to confirm carbon features reduce error only when a true carbon signal exists (`−5.40 bp` at `-0.8` vs. `0.00 bp` at `0.0`).
   - Scroll down to view the **5-Seed Reproducibility Summary (`[42, 7, 13, 21, 99]`)** and **Measured Fabric Ledger Overhead** (`7.03 s` local vs. `61.86 s` Fabric).
4. **Inspect Adversarial Screening (`FL Screening Monitor`):**
   - Select `Fabric · 2 Noisy · fixed (τ=2.5)`. Observe `Bank4` and `Bank5` spiking to gradient norms `~7.5–8.0` and getting rejected in all `100` rounds (`200/200` noisy rejected, `0/600` clean rejected).
   - Switch to `Local · 2 Noisy · plain` to see how unscreened FedAvg degrades from `9.84 bp` to `30.01 bp` on seed 42 (`30.60 ± 0.66 bp` across 5 seeds).
5. **Prove Ledger Immutability (`Fabric Audit Trail`):**
   - Select the anchored `reading` commitment (`Block #32`, `Org1MSP`), click **Verify Commitment** (`COMMITMENT VERIFIED`), then click **Simulate Tamper** (`energy_micro_kwh + 1`) to observe **TAMPER DETECTED** as the recomputed salted SHA-256 commitment diverges from the Fabric ledger.

---

## Pre-Flight Checklist for Presentation / Viva Day

Before demonstrating GreenFed-XAI on a presentation laptop:

- [ ] **Verify all 28 automated tests pass:**
  ```powershell
  .\runtime\python.exe -B -m unittest discover -s . -p "test_*.py" -v
  ```
- [ ] **Verify offline archived demo & SHA-256 release manifest (`runs/phase9/manifest.json`):**
  ```powershell
  .\runtime\python.exe -B phase9.py --strict
  ```
- [ ] **Open interactive HTML presentation deck** (`docs/slides.html`) in a browser tab alongside the live dashboard (`http://127.0.0.1:8765`).
- [ ] **Check firewall / port availability:** Confirm TCP port `8765` is free (or override with `--port <PORT>`).
- [ ] *(Optional live ledger check)* Run `.\run-phase5.bat --verify "D:\greenfed-xai\runs\phase5\20261201T102722506733Z"` to replay peer queries directly against persisted Hyperledger Fabric `2.5.16` LevelDB state.

---

## Project Documentation & Presentation Deck

| Resource | Description | Link |
|---|---|---|
| **Setup & Reproducibility Guide** | Environment layout, per-phase commands, and offline demo checklist | [docs/SETUP_AND_REPRODUCIBILITY.md](docs/SETUP_AND_REPRODUCIBILITY.md) |
| **Technical Project Report** | Full academic report with 5-seed tables, Section 5 comparisons & limitations | [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) |
| **Slide Deck (Markdown & HTML)** | 12-slide presentation script & standalone browser deck (`←` / `→` keys) | [docs/SLIDES.md](docs/SLIDES.md) · [docs/slides.html](docs/slides.html) |
| **Viva & Demo Notes** | 2-minute live `P009-B00` walkthrough & anticipated examiner Q&A | [docs/VIVA_NOTES.md](docs/VIVA_NOTES.md) |
| **Phase 9 Release Manifest** | SHA-256 checksums & offline verification status for all 18 deliverables | [runs/phase9/manifest.json](runs/phase9/manifest.json) |
