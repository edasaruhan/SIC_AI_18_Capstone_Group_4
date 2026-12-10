# YouthShield AI

Explainable count regression of **reported gambling-related problem indicators** (0–7) among young adults aged 19–34, using a public Portuguese survey. The project asks whether information on gambling motives and beliefs, and on perceived advertising exposure, improves prediction beyond demographics and gambling behaviour. The outcome is **not a clinical diagnosis or a validated scale**. The project produces aggregate research results only; it gives no individual scores or advice.

Samsung Innovation Campus × Yeşilay capstone project · individual project.

**Language.** The documentation, code comments and panel of this repository are in English. The project's experiment protocol and approval records were written in Turkish and are not included here; the English reports of Submissions 4 and 5 describe the methods they fix. One exception remains in code: two hash-locked export scripts (`scripts/p2_report.py`, `scripts/p2_final.py`) and their tests contain fixed Turkish metadata strings (a data-attribution line and a sharing-status note) that are written into private output files. They are left unchanged because they belong to the output format of the runs that produced the results.

## What this repository contains

| Folder | Content |
|---|---|
| `scripts/` | Hash-locked pipeline code: quality control and ingest, semantic rules, split and shared folds, feature-scope lock, disclosure control, descriptive EDA, model runner and evaluation (Submission 4), report export, final selection / tuning / test / second-subsample validation / explanation (Submission 5) |
| `config/` | Code and model locks, source hashes, authorisation **templates** (no filled authorisations) |
| `docs/` | Questionnaire item lists (public survey text) read by the data-dictionary script and its tests |
| `tests/`, `tests_report/`, `tests_final/` | Synthetic tests only (no participant data) |
| `panel/` | Local aggregate-only results panel (Submission 6), with a synthetic fixture generator and tests |
| `reports/` | Final reports of Submissions 4, 5 and 6 (Word documents) |

**Not in the repository, by design:** the raw data archive, any participant-level or derived row, split indices, out-of-fold predictions, fitted models, private run records and ledgers, filled authorisation files, and the disclosure review records. The repository does contain the file names and SHA-256 references of some private inputs: `config/p2_protected_hashes.json`, two build scripts (`scripts/build_data_dictionary.py`, `scripts/build_p12_artifacts.py`) and two tests pin them for integrity checks. A hash identifies a file; it does not contain the file's content.

## Data

*National survey on online gambling activities among young people in Portugal* (Farias & Antunes, 2024), Open Science Framework, https://doi.org/10.17605/OSF.IO/JEK2T. The data note (Farias & Antunes, 2025, *F1000Research, 13*, 893, https://doi.org/10.12688/f1000research.152851.2) states that the data are available under the Creative Commons Attribution 4.0 International licence. The data were changed and processed for this project. The data are **not** redistributed here; download them from OSF.

## Environments

Two separate Python 3.12.10 environments are used. The model environment must not receive extra packages: real runs compare it with its recorded freeze before starting.

Run the following from the repository root in Windows PowerShell:

```powershell
# Model environment (pipeline and tests)
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt

# Panel environment (Streamlit; kept apart from the model environment)
py -3.12 -m venv .venv-panel
.venv-panel\Scripts\python.exe -m pip install -r panel\requirements-panel-lock.txt
```

`py` is used only to create the environments with the explicit `-3.12` switch; afterwards every command uses the environment's own `python.exe`.

## Synthetic tests

**From a clean clone: the synthetic panel.** The panel tests and the synthetic panel need no project data and run from a fresh clone (commands below).

**Model tests: author's environment only.** The pipeline checks the hashes of its 59 protected inputs before anything else. 39 of them are deliberately absent from this repository: 21 private design files under `private/`, 12 external audit records, the raw data archive and five Turkish protocol and approval records. One more, the root `README.md`, is present but replaced by this English README, so it no longer matches its recorded hash. The integrity check of the real-data pipeline therefore fails in a clean clone: `scripts\p2_cli.py status` returns `REFUSED`, and the model tests that depend on these inputs fail at the same check. The commands below are recorded for the author's environment, where the protected inputs are present:

```powershell
cmd /c ".venv\Scripts\python.exe -B -m unittest discover -s tests <NUL"
cmd /c ".venv\Scripts\python.exe -B -m unittest discover -s tests_report <NUL"
cmd /c ".venv\Scripts\python.exe -B -m unittest discover -s tests_final <NUL"
.venv\Scripts\python.exe -B scripts\p2_cli.py status
```

Author's environment (8 December 2026, original version of the code; see Code revision): 304, 50 and 99 tests OK; the status line reports `"status": "OK"`. Not reproducible from a clean clone, as explained above. Standard input is redirected to `NUL` because one synthetic test checks that an interactive confirmation prompt rejects empty input.

Panel tests and the synthetic panel, from the `panel` folder:

```powershell
cd panel
..\.venv-panel\Scripts\python.exe make_synthetic_release.py
..\.venv-panel\Scripts\python.exe -m unittest discover -s tests
..\.venv-panel\Scripts\python.exe -m streamlit run app.py
```

Expected: 29 tests OK (author's panel environment, 10 December 2026, this repository version). `make_synthetic_release.py` writes the folder `panel\synthetic_release\`; it is generated output and is not committed. The panel opens on `localhost` only and shows a "SYNTHETIC DATA" banner. With synthetic data, every number on screen is random and is not a project result.

Panel details (principles, checks and the local exclude note): [`panel/README.md`](panel/README.md).

## Real-data runs

Real-data steps are not reproducible from this repository alone, by design. Each one needs the data archive (verified against `config/source.json`), a filled single-use authorisation file and an interactive confirmation, and it writes only to a private, non-synchronised local folder. The steps, in order, were: ingest and quality control → split → descriptive EDA → nested cross-validation exploration (930 fits) → evaluation → report export (Submission 4); final selection → explanation → final tuning and refit (at most 26 fits) → one locked-test evaluation → second-subsample validation → report export (Submission 5). The experiment protocol (v1.0, not included here) fixed every rule in advance.

## Code revision

The results in the reports were produced with the original version of the code. In this repository copy, comments and docstrings were shortened and the integrity hashes (protected-file list, locks and authorisation templates) were updated to match. Apart from these updated hash constants, which also appear as expected values in four tests, no executable statement changed. The test counts above refer to the original version.

## Results and reports

The final reports of Submissions 4, 5 and 6 are Word documents in `reports/`. Results are shared only inside the reports.

| No. | Report | File |
|---|---|---|
| 04 | Data Preparation, Feature Engineering and Model Exploration | [YouthShield_AI_Submission4_Data_Preparation_Model_Exploration.docx](reports/YouthShield_AI_Submission4_Data_Preparation_Model_Exploration.docx) |
| 05 | Model Refinement and Test Submission | [YouthShield_AI_Submission5_Model_Refinement_Test.docx](reports/YouthShield_AI_Submission5_Model_Refinement_Test.docx) |
| 06 | Deployment | [YouthShield_AI_Submission6_Deployment.docx](reports/YouthShield_AI_Submission6_Deployment.docx) |

The Submission 5 report does not report the MPD and MAE of the test set and the second subsample. Standalone result CSV and PNG files are not part of this repository. The panel therefore runs here only with its synthetic fixture.

## Privacy rules

- Displayed cells n ≥ 10, subgroups n ≥ 30, with complementary suppression and difference checks. The thresholds are not an anonymity guarantee.
- Null-model and Dummy values, target summaries and the frequency of predictions above 7 stay private.
- The panel shows only reviewed files listed with their hashes; it has no filters, no uploads and no prediction endpoint.

## References

- Farias, A. R., & Antunes, A. C. (2024). *National survey on online gambling activities among young people in Portugal* [Data set and questionnaire]. Open Science Framework. https://doi.org/10.17605/OSF.IO/JEK2T
- Farias, A. R., & Antunes, A. C. (2025). Dataset of a national survey on online gambling activities among young people in Portugal (Version 2). *F1000Research, 13*, 893. https://doi.org/10.12688/f1000research.152851.2
