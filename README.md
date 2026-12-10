# YouthShield AI

*A capstone project for Samsung Innovation Campus × Yeşilay.*

YouthShield AI uses explainable count regression to model the number of self-reported gambling-related problem indicators (0–7) among young adults aged 19–34 in a publicly available Portuguese survey. The project examines whether gambling motives, beliefs and perceived advertising exposure improve prediction beyond demographics and gambling behaviour.

The project reports aggregate research findings only and gives no individual scores or advice. The indicator count is **not a clinical diagnosis or a validated scale**.

## Reports

| No. | Report | File |
|---|---|---|
| 04 | Data Preparation, Feature Engineering and Model Exploration | [Word report](reports/YouthShield_AI_Submission4_Data_Preparation_Model_Exploration.docx) |
| 05 | Model Refinement and Test Submission | [Word report](reports/YouthShield_AI_Submission5_Model_Refinement_Test.docx) |
| 06 | Deployment | [Word report](reports/YouthShield_AI_Submission6_Deployment.docx) |

Results are shared only inside the reports. The Submission 5 report does not report the MPD and MAE of the test set and the second subsample. Standalone result CSV and PNG files are not part of this repository.

## Quick start: synthetic results panel

The panel needs no project data and runs from a fresh clone. Because result files are not in the repository, it runs here only with its synthetic fixture. From the repository root in Windows PowerShell (Python 3.12.10):

```powershell
py -3.12 -m venv .venv-panel
.venv-panel\Scripts\python.exe -m pip install -r panel\requirements-panel-lock.txt
cd panel
..\.venv-panel\Scripts\python.exe make_synthetic_release.py
..\.venv-panel\Scripts\python.exe -m unittest discover -s tests
..\.venv-panel\Scripts\python.exe -m streamlit run app.py
```

Expected: 29 tests OK (author's panel environment, 10 December 2026, this repository version). `make_synthetic_release.py` writes the folder `panel\synthetic_release\`; it is generated output and is not committed. The panel opens on `localhost` only and shows a "SYNTHETIC DATA" banner. With synthetic data, every number on screen is random and is not a project result. Details: [`panel/README.md`](panel/README.md).

## What this repository contains

| Folder | Content |
|---|---|
| `scripts/` | Hash-locked pipeline code: quality control and ingest, semantic rules, split and shared folds, feature-scope lock, disclosure control, descriptive EDA, model runner and evaluation (Submission 4), report export, final selection / tuning / test / second-subsample validation / explanation (Submission 5) |
| `config/` | Code and model locks, source hashes, authorisation **templates** (no filled authorisations) |
| `docs/` | Questionnaire item lists (public survey text) read by the data-dictionary script and its tests |
| `tests/`, `tests_report/`, `tests_final/` | Synthetic tests only (no participant data) |
| `panel/` | Local aggregate-only results panel (Submission 6), with a synthetic fixture generator and tests |
| `reports/` | Final reports of Submissions 4, 5 and 6 (Word documents) |

**Not in the repository, by design:** the raw data archive, any participant-level or derived row, split indices, out-of-fold predictions, fitted models, private run records and ledgers, filled authorisation files, the disclosure review records, and the project's experiment protocol and approval records (written in Turkish). Some private inputs appear only as file names and SHA-256 references for integrity checks; a hash identifies a file but does not contain its content.

## Data

*National survey on online gambling activities among young people in Portugal* (Farias & Antunes, 2024), Open Science Framework, https://doi.org/10.17605/OSF.IO/JEK2T. The data note (Farias & Antunes, 2025, *F1000Research, 13*, 893, https://doi.org/10.12688/f1000research.152851.2) states that the data are available under the Creative Commons Attribution 4.0 International licence. The data were changed and processed for this project. The data are **not** redistributed here; download them from OSF.

## Model environment and tests (author's environment)

The model environment is separate from the panel environment and must not receive extra packages: real runs compare it with its recorded freeze before starting.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
cmd /c ".venv\Scripts\python.exe -B -m unittest discover -s tests <NUL"
cmd /c ".venv\Scripts\python.exe -B -m unittest discover -s tests_report <NUL"
cmd /c ".venv\Scripts\python.exe -B -m unittest discover -s tests_final <NUL"
.venv\Scripts\python.exe -B scripts\p2_cli.py status
```

**These checks do not pass from a clean clone.** The pipeline checks the hashes of its 59 protected inputs before anything else. 39 of them are deliberately absent from this repository (21 private design files, 12 external audit records, the raw data archive and five Turkish protocol and approval records), and the root `README.md` has been replaced by this English README. In a clean clone, `scripts\p2_cli.py status` therefore returns `REFUSED`, and the model tests that depend on these inputs fail at the same check.

Author's environment (8 December 2026, original version of the code): 304, 50 and 99 tests OK; the status line reports `"status": "OK"`. Standard input is redirected to `NUL` because one synthetic test checks that an interactive confirmation prompt rejects empty input.

## Real-data runs

Real-data steps are not reproducible from this repository alone, by design. Each one needs the data archive (verified against `config/source.json`), a filled single-use authorisation file and an interactive confirmation, and it writes only to a private, non-synchronised local folder. The steps, in order, were: ingest and quality control → split → descriptive EDA → nested cross-validation exploration (930 fits) → evaluation → report export (Submission 4); final selection → explanation → final tuning and refit (at most 26 fits) → one locked-test evaluation → second-subsample validation → report export (Submission 5). The experiment protocol (v1.0, not included here) fixed every rule in advance.

## Code revision

The results in the reports were produced with the original version of the code. In this repository copy, comments and docstrings were shortened and the integrity hashes (protected-file list, locks and authorisation templates) were updated to match. Apart from these updated hash constants, which also appear as expected values in four tests, no executable statement changed. The test counts above refer to the original version. Two hash-locked export scripts (`scripts/p2_report.py`, `scripts/p2_final.py`) and their tests keep fixed Turkish metadata strings that are written into private output files; they belong to the output format of the runs that produced the results.

## Privacy rules

- Displayed cells n ≥ 10, subgroups n ≥ 30, with complementary suppression and difference checks. The thresholds are not an anonymity guarantee.
- Null-model and Dummy values, target summaries and the frequency of predictions above 7 stay private.
- The panel shows only reviewed files listed with their hashes; it has no filters, no uploads and no prediction endpoint.

## References

- Farias, A. R., & Antunes, A. C. (2024). *National survey on online gambling activities among young people in Portugal* [Data set and questionnaire]. Open Science Framework. https://doi.org/10.17605/OSF.IO/JEK2T
- Farias, A. R., & Antunes, A. C. (2025). Dataset of a national survey on online gambling activities among young people in Portugal (Version 2). *F1000Research, 13*, 893. https://doi.org/10.12688/f1000research.152851.2
