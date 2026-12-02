# India Trending Replay

Replay the historical India YouTube Trending archive from 14 November 2017 to 14 June 2018. Trend Radar compares the share of observed new entrants across weeks. Persistence Replay shows historical pooled-model scores, outcomes and signed score factors for replay cases with source identifiers omitted. Methods shows the source and coverage audit, retrospective benchmark, calibration and topic review.

Use **Try a video** to enter a scenario for a video at its first chart appearance. The historical model estimates the chance of appearing on at least three of the first eight days and shows what raised or lowered the score. Rebuild older bundles to include the scenario scorer.

## Build from the source

Use Python 3.12 from the project directory.

```bash
python -m pip install -r requirements.txt
python fetch_data.py data/raw
python -m yci.build --data-dir data/raw --output artifacts
python -m pytest -q
python -m streamlit run app.py --server.headless true
```

If Kaggle requires a login or network access is unavailable, run `python fetch_data.py data/raw --archive PATH_TO_ORIGINAL_ZIP`. The installer verifies both version 115 members and reuses completed installations on rerun. `data/raw` is the CLI's logical path. The installed members live in `data/datasets/<dataset_id>`, and `data/current.json` points to the completed snapshot. Keep the retained archive in `data/youtube-new-115.zip` for offline reinstall. The array and sample fingerprints bind the review to the fitted taxonomy and numerical environment. Use the numerical versions from the lock. A changed fit requires regenerated samples and an explicit re-review before publishing.

`python -m yci.radar data/raw .scratch/topic_samples.json` regenerates private review samples. Create the output directory first. `python -m yci.forecast data/raw` reruns the forecast diagnostic. Adding `--gap-only` reproduces the earlier coverage policy. The release build always enforces Revision 2.

## Run a portable release

Extract the release ZIP, change into the extracted directory, then install from `requirements.txt` and run the Streamlit command above. Once dependencies are installed, the app runs offline and opens the validated immutable bundle under `artifacts/releases`. The demo starts with June 4–10. Open **Screen previews and trailer commentary**, select a scored case in **Persistence Replay**, then open **Methods** for baseline improvement and coverage.

For an application-level readiness check, run `python -m yci.readiness`. For URL-based checks use a browser session and confirm the displayed release ID. Streamlit's transport health endpoint alone cannot attest release validation.

## Rollback

Preserve the previous app code, lock and complete release directory. Restore that code and lock, install the matching environment if necessary, run `python -m yci.build --output artifacts --activate RELEASE_ID`, restart Streamlit and confirm the displayed release ID. The pointer changes only after validation. A running app pins its validated release until restart. To run a previous portable ZIP on its own, extract it in a separate directory and launch its bundled app and pointer.

The source spec is [Revision 2](<YouTube_Creator_Intelligence_3_Day_Ship_Spec (2).md>). The [experiment ledger](EXPERIMENT_LEDGER.md) records the retrospective policy sequence and the post-fit review outcome.
