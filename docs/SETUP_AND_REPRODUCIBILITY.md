# GreenFed-XAI — Setup & Reproducibility Guide

## 1. Environment Overview

This repository is self-contained for Windows (`x64`) with:
- **Portable Python 3.12.10** under `runtime\python.exe` with pinned libraries in:
  - `runtime\phase3_lib` (`torch==2.7.1`, `xgboost==3.0.2`, `numpy==2.2.6`, `scipy==1.15.3`)
  - `runtime\phase4_lib` (`flwr==1.13.1`, `cryptography==42.0.8`)
  - `runtime\phase7_lib` (`fastapi==0.165.0`, `uvicorn==0.55.0`, `shap==0.51.0`, `pandas`, `scikit-learn`)
- **Hyperledger Fabric 2.5.16** native Windows binaries (`fabric\bin\`), TypeScript chaincode (`fabric\src\`), and **Node.js v24.20.0** (`npm.cmd` in PowerShell if execution policy blocks `npm.ps1`).
- **React + Vite + TypeScript + Tailwind CSS v4** frontend compiled under `frontend\dist\`.

## 2. Clean Setup & One-Click Phase Launchers

Run every command from the repository root (`d:\greenfed-xai`):

| Phase | Purpose | Windows Launcher / Command |
|---|---|---|
| **Phase 1** | Synthetic dataset & OLS baseline (100 or 10,000 bonds) | `.\run-phase1.bat` or `.\runtime\python.exe -B demo.py --profile paper-size` |
| **Phase 2** | Ed25519 sensor registry, oracle checks & bond join | `.\run-phase2.bat --profile paper-size` |
| **Phase 3** | Centralized baselines (Linear, XGBoost, MLP) across 3 carbon effects | `.\run-phase3.bat --profile paper-size --all-effects` |
| **Phase 4** | Eight-bank Flower FedAvg (balanced/skewed, equal/sample, 100 rounds) | `.\run-phase4.bat --profile paper-size --rounds 100` |
| **Phase 5** | Hyperledger Fabric 2.5.16 permissioned evidence anchor & tamper check | `.\run-phase5.bat` (or `--verify "D:\greenfed-xai\runs\phase5\<run>"`) |
| **Phase 6** | Gradient-norm screening (0/1/2 noisy banks) + Fabric screen chaincode | `.\run-phase6.bat` (or `--local-only`) |
| **Phase 7** | Exact SHAP explanations & interactive React + FastAPI dashboard | `.\run-phase7.bat` (serves `http://127.0.0.1:8765`) |
| **Phase 8** | 5-seed (`42,7,13,21,99`) experiments, overhead & archived SVG plots | `.\run-phase8.bat --profile paper-size` |
| **Phase 9** | Offline smoke reproduction, archived demo verification & release manifest | `.\run-phase9.bat` |

## 3. Running the Complete Automated Test Suite

```powershell
.\runtime\python.exe -B -m unittest discover -s . -p "test_*.py" -v
```

To rebuild the frontend bundle after UI changes (PowerShell):

```powershell
Set-Location frontend
npm.cmd run build
```

## 4. Presentation Fallback (Offline Mode)

If the live Hyperledger Fabric network cannot be started on the presentation laptop:
1. Run `.\run-phase9.bat` (or `.\runtime\python.exe -B phase9.py --strict`) to verify offline smoke reproduction and all archived Phase 5–8 commitments.
2. Launch `.\run-phase7.bat` and open `http://127.0.0.1:8765`. All 4 dashboard views load from frozen, checksummed artifacts under `runs\` and compute live PyTorch + Exact SHAP explanations locally.

