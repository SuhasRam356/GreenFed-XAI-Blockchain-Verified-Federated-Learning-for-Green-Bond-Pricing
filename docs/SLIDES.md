# GreenFed-XAI — Presentation Slide Deck

---

## Slide 1 · Title
**GreenFed-XAI: Blockchain-Verified Federated Learning & Explainable AI for Green Bond Pricing**  
*Suhas R. · Department of Computer Science & Engineering*  
8 Virtual Banks · 10,000 Synthetic Solar Bonds · Hyperledger Fabric 2.5.16 · Exact SHAP

---

## Slide 2 · Problem & Core Concept
- **Target:** Predict **yield spread** (`bond yield − matched benchmark yield`, in **basis points `bp`**).
  - Example: `6.80% − 6.00% = 80 bp`. Coupon is a separate model input.
- **Three Industry Challenges:**
  1. **Unverified ESG Data:** Greenwashing / corrupted IoT carbon readings.
  2. **Bank Data Silos:** Institutions cannot pool private bond portfolios.
  3. **Opaque Pricing & Audit:** Black-box neural spreads lack verifiable provenance.

---

## Slide 3 · Research Question & Contributions
> *On identical simulated portfolios, how much do verified environmental readings and screened model updates change prediction error, and what time and storage does the audit trail cost?*

- **Controlled Simulation:** 3 carbon-effect regimes (`0.0`, `-0.3`, `-0.8 bp/pt`), 5 seeds (`42, 7, 13, 21, 99`).
- **End-to-End Provenance:** Registered Ed25519 sensor $\to$ Oracle validation $\to$ Screened Flower FedAvg $\to$ Exact SHAP $\to$ Fabric 2.5.16 commitment.

---

## Slide 4 · End-to-End Architecture (Phases 1–7)
1. **IoT Gateway & Oracle (`oracle.py`):** Ed25519 signatures, 90-min freshness, calibration expiry, `±12`-pt jump check.
2. **Federated Learning (`phase4.py`):** 8 virtual banks, PyTorch `128-64-32-1` MLP (`ReLU`, `0.2` dropout), 100 rounds.
3. **Update Screening (`phase6.py`):** Euclidean norm `||ΔW||₂ / 0.06`, `τ = 2.5`, quorum `≥ 5` accepted & timely.
4. **Hyperledger Fabric (`fabric/`):** 2 Peer Orgs (`Org1MSP`/`Org2MSP`), Raft orderer, salted SHA-256 commitments.
5. **Exact XAI & UI (`phase7.py` + `frontend/`):** Exact Shapley (`<10⁻⁴ bp` gap) + 4-view React/FastAPI studio.

---

## Slide 5 · Oracle Validation & Trust Boundary
- **Coverage across 5 seeds:** `99.87% ± 0.07%` (`13.0 ± 6.6` missing / `10,000` bonds).
- **Jump Rejection:** `144.8 ± 18.8` sudden-jump anomalies blocked per seed.
- **Honest Trust Boundary:** Steady `+20%` upward intensity bias on `25/500` devices passes cryptographic & jump checks (`-9.70 ± 0.63` carbon score bias). Signatures prove *origin*, not physical sensor calibration.

---

## Slide 6 · Baseline & Federated Accuracy (5 Seeds, `effect = -0.8`)
- **Training Mean:** `28.82 ± 0.39 bp` RMSE
- **Linear / XGBoost / Centralized MLP:** `8.69–8.79 bp` RMSE (near `8 bp` generator noise floor)
- **Clean FedAvg (Equal / Sample):** `9.87 ± 0.25 bp` RMSE (`9.09%` MAPE)
- **Carbon Incremental Value:** Adding verified carbon cuts MLP RMSE by **`-5.40 bp`** at `-0.8` (`16.33 → 10.93 bp`), `-0.77 bp` at `-0.3`, and `0.00 bp` at `0.0`.

---

## Slide 7 · Adversarial Screening Results (5 Seeds)
- **2 Noisy Banks (`+120 bp` corruption):**
  - Unscreened Plain FedAvg: **`30.60 ± 0.66 bp`** RMSE (`100%` attack acceptance)
  - **GreenFed-XAI Fixed (`τ = 2.5`):** **`9.84 ± 0.24 bp`** RMSE (**67.8% reduction**, `100%` noisy rejected, `0%` false rejects)
- **Lesson Learned (`calibrated` 99th-pct cutoff):** Tight pilot-calibrated cutoffs (`~0.81`) skipped `89–90` rounds on seeds `7` and `21` (`14.83 ± 6.80 bp`), proving fixed `τ = 2.5` is more robust across seeds.

---

## Slide 8 · Explainable AI (Exact SHAP Across 5 Seeds)
- Exact interventional Shapley over frozen 100-bond training background (`M=5`, `2⁵=32` coalitions).
- **Mean `|SHAP|` Ranking:**
  1. Credit Rating Tier: `14.69 ± 1.71 bp`
  2. **Verified Carbon Score: `9.99 ± 0.56 bp`**
  3. Years to Maturity: `6.08 ± 0.43 bp`
  4. ESG Controversies: `5.38 ± 0.40 bp`
  5. Coupon Rate: `3.26 ± 0.78 bp`
- **Counterfactual Carbon Shift (`20 → 80`):** **`-39.25 ± 1.16 bp`** spread reduction.

---

## Slide 9 · Hyperledger Fabric Overhead & Security
- **Commit Latency:** `7.03 s` local vs. `61.86 s` Fabric for 100 rounds (`548.2 ms/round`, `1.82 tx/s`).
- **Payload Size:** `32-byte` on-chain commitment vs. `589-byte` reading, `792-byte` explanation, `4.62 KB` signed round verdict.
- **Storage:** `133.56 MiB` (`fabric/network`), `4.14 MB` (`peer1` ledger), `4.11 MB` (`peer2` ledger).
- **Contract Tests:** Rejected old replays, bad signatures, future timestamps, score jumps, wrong verifier, duplicate banks, stale source hashes, and quorum failures (`4/6 < 5`).

---

## Slide 10 · Live Interactive Dashboard (Phase 7)
1. **Bond Trace & XAI Studio:** Sensor $\to$ SHAP waterfall (`additivity gap < 10⁻⁴ bp`) $\to$ live What-If sliders.
2. **Model & Portfolio Benchmarks:** Cross-effect & per-bank (`Bank1`–`Bank8`) evaluation.
3. **Federated Screening Monitor:** 100-round gradient norm trajectories vs. `τ = 2.5`.
4. **Fabric Audit & Tamper Verifier:** Interactive JSON editor + `Simulate Tamper` commitment check.

---

## Slide 11 · Limitations & Future Work
- Synthetic generator cannot prove real-world greenium coefficients.
- Off-chain verifier sees individual bank update tensors (needs Secure Aggregation / DP for formal privacy).
- Future: Cross-chain oracle federation, adaptive momentum-aware norm bounds, real smart-meter hardware.

---

## Slide 12 · Conclusion
- **Reproducible:** All 9 phases deterministic, automated (`test_demo`–`test_phase9`), offline-demo ready.
- **Verifiable:** Every predicted spread traces cryptographically from sensor signature to SHAP waterfall to Hyperledger Fabric commitment.

