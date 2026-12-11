# Yeast ND2 pipeline — per-cell fluorescence for the shared well plate

Measures every cell in the Nikon ND2 images of **this plate** (Well`<Row><Col>`_Seq`<NNNN>`.nd2,
60x oil, channels GFP10 / mCh10 / BFP10 / Brightfield) and writes one tidy table of cells.
Every group on the plate uses the same code, the same settings and the same shared control
wells; groups differ only in which rows of `samples.csv` are theirs.

It is **not** set up for other microscopes, objectives or plates: cell size, nuclear size,
background and saturation settings in `config.yaml` were chosen for these images.

**Results:** [all groups compared](RESULTS_ALL.md) · [Group 3](RESULTS_G3.md). To publish a
results page for your group after `run_all.py`: `python make_results_page.py results/<group> --group <group>`,
then commit `RESULTS_<group>.md` and `results_<group>/` (small files only; no images or cells.csv).
For a whole-plate run: `python make_results_page.py results/full --all` writes `RESULTS_ALL.md` and `results_all/`
(add `--highlight <group>` to shade one group and name its clones).
Each page has three figures, one per question the course script asks of the constructs: expression level
(with synthetic ÷ TEF1 above each group), nuclear localisation against the reference strains, and noise vs
expression level. `simple_plots.py` draws them from the single cells of the run's `cells.csv` (checked
against the analysis tables first) in journal layout - green and red in separate panels, the legends on the
page; the detailed figures of a run stay in its `analysis*/figures/` folder.

## 1. Install (once per computer)

Use Python **3.11** (the version everything was developed and tested with; the locked
package versions are not guaranteed to install on other Python versions).

```
cd yeast_nd2_pipeline
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pytest -q tests          # must end with "passed", no failures
```

`requirements-lock.txt` holds the exact versions every published result was made with.
On first use Cellpose downloads its `cyto3` model weights (internet needed once).
Runs use the CPU (`use_gpu: false`); keep it that way, GPU results can differ slightly.

On Windows, `yeast.cmd` in the folder above is a shortcut: `.\yeast run_pipeline.py .` runs
`yeast_nd2_pipeline\.venv\Scripts\python.exe run_pipeline.py .` from the ND2 folder.

## 2. Add your group's wells to `samples.csv`

Your wells are currently `role = other` (ignored). For each of your wells fill in:

| column | example | notes |
|---|---|---|
| strain | `G5 #1-1` | unique name per well |
| group | `G5` | **the same spelling in every row** (G5 / Group 5 mixed is refused) |
| promoter | `TEF` | the promoter names you will compare |
| reporter_channel | `green` or `red` | which fluorophore your construct carries |
| fluorophore, construct | `mNeonGreen`, `TEF_green` | |
| clone | `1` | clones are analysed separately before being compared |
| role | `sample` | |
| expected_localisation | `nucleus` | |

Do **not** change the control rows (role `intensity_reference`, `localisation_reference`,
`background`): they are shared by all groups.

**TagBFP:** every `role = sample` cell is also normalised to TagBFP (`*_bfp_ratio`).
This assumes your construct carries TagBFP like Group 3's. If it does not, tell whoever
maintains the pipeline before running, or ignore the `*_bfp_ratio` columns.

Check the sheet and the file mapping (takes seconds, reads no pixels):

```
python samples.py <nd2_folder>
```

## 3. Look before you run (optional, uses tuning fields only)

```
python preview_group.py <nd2_folder> --group G5          # overview picture of your wells
python preview_background.py <nd2_folder> --group G5     # background + autofluorescence
```

## 4. Run everything with one command

```
python run_all.py <nd2_folder> --group G5            # first run, ~30 s per field on a CPU
python run_all.py <nd2_folder> --group G5 --resume   # reruns reuse processed fields (~1 min)
```

This runs the pipeline, then validation, then the analysis and figures. It **stops
before the analysis if validation fails** (`--force-analysis` overrides this for
inspection only; the summary is then marked). Results go to `results/G5/`
(or `results/plate/` without `--group`); the files you will read are
`analysis_G5/summary.txt` and `analysis_G5/figures/`.

The steps can also be run separately, as described below.

**Recommended: one full-plate run, shared with everyone.** One person runs

```
python run_pipeline.py <nd2_folder> --out results/plate
```

(all filled-in groups + controls; about 30 s per field on a laptop CPU). Everyone then uses
the same `cells.csv`, filtering on the `team` column. Adding a group later: fill its rows,
then rerun with `--resume` into the same folder — only the new wells are segmented.

A single group can also run just its wells plus the shared controls:

```
python run_pipeline.py <nd2_folder> --group G5 --out results/G5
```

Your numbers do **not** depend on which other groups are in the run: the field background
check is referenced to the control wells, autofluorescence comes only from the background
strains, and the validation uses only control wells.

## 5. Validate (required before interpreting anything)

```
python validate.py results/plate
```

Uses only the held-out fields (positions 2–3, never used for tuning). Checks that the
nuclear-localisation references come out in the right order (nucleus > cytoplasm >
membrane) and that BY4741 is near zero after correction. It exits with an error and a
large banner if anything fails.

## Outputs

| file | content |
|---|---|
| `cells.csv` | one row per segmented object; required columns first, all flags kept; `passed_filters` marks usable cells |
| `run_log.json` | software versions, code fingerprint (and git commit if tracked), full config, sample-sheet hash, input file sizes/dates, per-image cell and filter counts, background outliers, autofluorescence comparison, warnings |
| `validation_report.json` | every validation check with numbers (`validation_output.txt`: the printout) |
| `analysis[_<group>]/summary.txt` | all analysis results in readable form, n with every value |
| `analysis[_<group>]/*.csv` | one table per analysis: expression, promoter_ratio, clone_agreement, ladder, localisation, bleedthrough, background_strains, noise |
| `analysis[_<group>]/figures/` | hist_expression, hist_normalised, noise_cv2, cv2_vs_mean, promoter_bars, ladder, localisation (PNG + SVG) |
| `cache/` | per-field results reused by `--resume` (refused if segmentation settings or code changed) |

Corrected values (`<ch>_mean`, `_integrated`, `_nuc_integrated`, `_nuc_fraction`) have
image background **and** autofluorescence removed; `*_bgonly` and `<ch>_af_subtracted` let
anyone recompute them.

**Known limitation:** the nucleus is found from the reporter channel itself (no separate
nuclear marker), so `*_nuc_fraction` is biased upward, most for diffuse proteins. Compare
constructs with each other and with the localisation references, not with an absolute value.

## Reproducing a published result

Same `requirements-lock.txt`, same `config.yaml` (compare `config_hash` in `run_log.json`),
same `samples.csv` (compare `sample_sheet_sha256`), same code (compare
`code_version.file_sha256_16`), same ND2 files (sizes in `input_files`).
