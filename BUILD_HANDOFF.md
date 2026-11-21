# India Trending Replay handoff

The validated release is active locally. [Portable ZIP](dist/India-Trending-Replay-3a3fb7d35bde.zip) · [Active release](artifacts/releases/3a3fb7d35bde7ac72a74f8ff8f467d9356e298e80421aba45925361ee4462f9b/manifest.json)

- Release ID `3a3fb7d35bde7ac72a74f8ff8f467d9356e298e80421aba45925361ee4462f9b`.
- Git branch `main` with a clean tracked worktree. The immutable bundle was built from clean input commit `5f4f7c4`. The final verification and handoff are in the subsequent commit. The artifact files and local evidence are ignored in Git.
- Real-data benchmark passed with 8,802 eligible videos and 1,033 evaluation cases. Exported B2 AP was **0.590883** versus B1 **0.520566**, a gain of 0.070317 with a paired channel-name interval of 0.027671 to 0.116092. B2 Brier was 0.143664.
- Verification included the clean install, source and cache checks, full real-data build, 13 passing pytest tests, raw-free app readiness, invalid-candidate handling, rollback and Chromium checks at 390 and 1,440 px. See the [13-gate checklist](RELEASE_CHECKLIST.md), [experiment ledger](EXPERIMENT_LEDGER.md) and [build log](.scratch/build-final.log).
- Five concurrent Chromium sessions completed 530 filter changes over five minutes with zero unhandled errors, a 0.485-second p95 and 233.2 MiB peak server RSS. [Browser results](.scratch/browser-five-sessions/browser-results.json)
- Open measurements are hosted availability, hosted memory allowance and host logs. Further language review applies to excluded topic groups if they are reconsidered.

Launch the active app from the workspace in PowerShell.

```powershell
.\.venv-clean\Scripts\python.exe -m streamlit run app.py --server.headless true
```

To rebuild with Python 3.12 from this directory.

```bash
python -m pip install -r requirements.txt
python fetch_data.py data/raw
python -m yci.build --data-dir data/raw --output artifacts
python -m pytest -q
python -m streamlit run app.py --server.headless true
```

For another machine, extract the portable ZIP and run the install and Streamlit commands there. The package serves the same immutable artifacts with raw data absent.
