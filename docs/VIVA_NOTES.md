# GreenFed-XAI — Viva & Live Demo Script

## 1. Two-Minute Live Demo Walkthrough (`P009-B00`)

1. **Launch the Dashboard**: Run `.\run-phase7.bat` and open `http://127.0.0.1:8765`.
2. **Trace One Green Bond (`Bond Trace & XAI`)**:
   - Select reference bond **`P009-B00`** (Bank2, Rating Tier 2, Tenor 9y, Coupon 3.9043%, Controversies 3).
   - Point to **1. Registered Device (`D009`)** and **2. Signed Carbon Reading**: Ed25519 signature valid, freshness age `30 min`, `reading_sha256` matches canonical payload, yielding verified `carbon_score = 40.30`.
   - Point to **3. Federated Model & Fabric**: Screened round-100 model (`fabric_2_fixed`, `Block #272` on channel `greenfed`) predicts the yield spread in basis points (`~118.71 bp`), with SHAP additivity gap `< 10⁻⁴ bp` (vs. `1.0 bp` tolerance) on background `greenfed/shap-bg/v1/seed-42/n-100`.
   - Drag the **Verified Carbon Score** slider in the **What-If Feature Simulator** from `40.3` to `80.0` to demonstrate how higher carbon efficiency lowers the predicted yield spread live.
3. **Compare Baselines (`Model Benchmarks`)**:
   - Show the held-out 1,500-bond comparison across Linear, XGBoost, Centralized MLP, Clean FedAvg, Unscreened 2-Noisy FedAvg, and Screened GreenFed-XAI, plus global mean `|SHAP|` feature rankings.
4. **Show Adversarial Screening (`FL Screening Monitor`)**:
   - Switch to `fabric-2-fixed` (2 noisy banks with `+120 bp` label corruption). Show the two corrupted banks (`Bank4`, `Bank5`) spiking at `~7.5–8.0` gradient norm while clean banks stay below `τ = 2.5` (`~0.35–0.65`), achieving **200/200 noisy updates rejected** and **0/600 clean updates falsely rejected**.
5. **Prove Immutability (`Fabric Audit Trail`)**:
   - Select the anchored `reading` commitment, click **Verify Commitment** (`COMMITMENT VERIFIED`), then click **Simulate Tamper** (`+1` micro-kWh) to trigger **TAMPER DETECTED** as the recomputed salted SHA-256 commitment diverges from the Fabric ledger.

---

## 2. Anticipated Examiner & Guide Questions

**Q1. What exactly is "yield spread" vs. "coupon"?**  
Yield spread is the bond's annual yield minus a same-currency, comparable-maturity benchmark yield on that observation date (`6.80% − 6.00% = 80 bp`). Coupon is the promised periodic interest rate set prior to pricing and is passed as an input feature (`coupon_pct`), never computed from the target.

**Q2. Did you use the original paper's dataset? Can your carbon coefficient prove a real-world "greenium"?**  
No. The supplied 3-page manuscript did not include code, dataset, or DOI. Our synthetic generator intentionally embeds a configurable carbon effect (`-0.8`, `-0.3`, or `0.0 bp/pt`) to validate pipeline recovery under controlled conditions; recovering our own synthetic parameter does not constitute market evidence of a real-world greenium.

**Q3. What happens if a sensor is consistently biased upward by 20% from hour zero?**  
As explicitly documented in our trust boundary, a registered device signing a steady `+20%` intensity bias with valid timestamps and smooth hour-to-hour transitions passes cryptographic signature and `±12`-point jump checks (surviving at `~−9.85` score points bias). Signatures prove *origin* and hashes prove *integrity*, not physical sensor calibration accuracy in the field.

**Q4. Why keep raw weights and evidence off-chain in Phase 5/6 instead of storing full tensors on Fabric?**  
Storing full 128-64-32 neural tensors and raw bank rows on-chain would bloat the ledger and expose private portfolio gradients. Instead, banks exchange tensors with an authorized verifier off-chain, and Hyperledger Fabric enforces signed verifier attestations, bank MSP membership (`Org1MSP`/`Org2MSP`), round bindings, quorum (`≥ 5`), and salted SHA-256 commitments (`32`-byte digests).

**Q5. How do your Phase 7 SHAP explanations verify correctness?**  
Because the model takes 5 inputs (`2⁵ = 32` feature coalitions), we compute **exact interventional Shapley values** over a frozen 100-bond training background and cross-check against `shap.ExactExplainer`. The sum `base_value + Σ SHAP` matches `predicted_bp` to within `< 10⁻⁴ bp` (4+ orders of magnitude tighter than the `1.0 bp` acceptance criterion).

**Q6. What is the measured cost of adding Hyperledger Fabric to 100 rounds of federated learning?**  
On identical weights and update decisions (`2-fixed` vs `fabric-2-fixed`), local screening runs 100 rounds in `~7.0 s` whereas Fabric-enforced commits take `~61.9 s` (`~548 ms` per-round ledger overhead, `~1.82 round-tx/s`), with `~4.6 KB` per signed round verdict JSON and `~133.6 MiB` total persisted Fabric peer/orderer/MSP state.

