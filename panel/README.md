# YouthShield AI — Aggregate results panel (Submission 6)

**Status:** development. The panel runs with a **synthetic** fixture only. A real release folder is created only after the per-output disclosure review and the author's approval.

## Principles

- The panel shows only the files of one **release folder**. The folder holds `panel_release.json`, which lists the name and SHA-256 of every file to display.
- **The panel computes no metric and draws no figure.** Tables are shown as the exported cell text and figures as ready PNG files. In the synthetic demo the ΔMPD forest plot is a PNG that the fixture generator draws in advance from the same synthetic rows as the block-contrast table. Two display steps go beyond showing a file as it is: the MAE table shows a selection of columns, and the reading example chooses its sentence by comparing the quoted interval with zero.
- There are no filters, no prediction service, no file upload and no free input. The panel binds to `localhost` and sends no usage statistics (`.streamlit/config.toml`).
- If any check fails, the panel shows nothing except the check code and a short message. Checks: release-list fields, allowed file names, hashes, unlisted files, CSV schema and row order, attribution line, synthetic marker, approval fields of a real release.
- Column lists match `scripts/p2_report.py`; the tests check this against the source text.

## Environment

The panel runs in its **own** environment, separate from the model environment (`.venv`). Model commands compare `.venv` with the recorded environment (`config/g1_env_record.json`) on every run, so no package is installed there.

```powershell
# once, in the repository root:
py -3.12 -m venv .venv-panel
.venv-panel\Scripts\python.exe -m pip install -r panel\requirements-panel-lock.txt
```

`.venv-panel\` and the generated `panel\synthetic_release\` are not committed. The repository `.gitignore` does not list them, so add both paths to the clone's own `.git\info\exclude` file (`/.venv-panel/` and `/panel/synthetic_release/`). This setting stays in the clone and is not pushed.

## Usage (from this folder)

```powershell
..\.venv-panel\Scripts\python.exe make_synthetic_release.py       # synthetic fixture: .\synthetic_release
..\.venv-panel\Scripts\python.exe -m unittest discover -s tests   # tests
..\.venv-panel\Scripts\python.exe -m streamlit run app.py         # panel, localhost only
```

To show another release folder, set `$env:YOUTHSHIELD_PANEL_RELEASE = '<folder>'` first. Only the author creates real release folders.

Every CSV must start with the data-attribution line; the panel validates it and shows the attribution in English.
