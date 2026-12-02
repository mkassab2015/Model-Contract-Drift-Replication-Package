# Model–Code Drift in Android Apps: Replication Package

This package accompanies the paper *Model–Code Drift in Android Apps: An Empirical Study of On-Device
ML Model Evolution*. It contains the notebooks that mine GitHub for Android apps with on-device
TensorFlow Lite and ONNX models, read the input/output contract of every model version from the
binary, relate model updates to the Java and Kotlin code that uses the model, and compute every
number, table and figure in the Results section. It also contains the static checker, the dataset of
model contracts with commit identifiers and checker verdicts, the codebook, the 80 labelled cases
with the labels of all raters and the adjudicated labels, and the prompts and raw replies of the
LLM raters.

## Layout

```
README.md
LICENSE                     MIT for code, CC BY 4.0 for data
requirements.txt
src/
  common.py                 paths, exclusion of custom Android distributions, contract comparison
  contract_check.py         static checker (code assumptions against the binary contract)
  drift.py                  per-repository co-change analysis, checker states and episodes
notebooks/
  01_discovery.ipynb            GitHub code search                      -> data/repos_candidates.csv
  02_model_histories.ipynb      model versions and binary contracts     -> data/model_versions.*
  03_cochange_and_checker.ipynb co-change pass, checker, sample         -> data/updates.csv, states.csv, episodes.csv
  04_results.ipynb              RQ1-RQ3, persistence, validation        -> results/*.csv, results_summary.txt
  05_llm_labels.ipynb           parse the LLM raters' replies           -> labelling/llm_labels_A/B.jsonl
  06_figures.ipynb              Figures 1 and 2, rows of Table 3        -> results/figures/, rq2_kinds_table.tex
  07_robustness_checks.ipynb    strata weights, window and cap checks   (printed)
data/                       mining outputs (see "Data" below)
labelling/                  codebook, rater guide, sample, labels, LLM prompts and replies
results/                    created by notebooks 04 and 06
```

## Requirements

Python 3.10 or later and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

Notebooks 01 to 03 also need `git` (2.30 or later, for partial clones) and `git-lfs` on the path,
a GitHub token with read access to public repositories in the environment variable `GH_TOKEN`, and
a network connection. Notebooks 04 to 06 run offline on the files in `data/` and `labelling/` and
finish in a few minutes on a laptop.

By default the notebooks read and write the folders of this package. The locations can be changed
with the environment variables `DATA_DIR`, `LABELS_DIR`, `RESULTS_DIR` and `CLONE_DIR`, for example
to keep the data on a mounted Google Drive when running in Colab. Start Jupyter from the
`notebooks/` folder so that `../src` is found.

## Reproducing the results

The quickest way to check the paper's numbers is to run the analysis notebooks on the included data:

```
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 04_results.ipynb 06_figures.ipynb
```

`results/results_summary.txt` then holds every table printed by notebook 04. The table below maps
the main numbers of the paper to the place where they are computed.

| Paper | Number | Notebook, output |
|---|---|---|
| Model Histories and Binary Contracts | 31,894 readable versions in 8,810 repositories; LFS pointers, placeholders, unreadable files | 04, "Model versions" |
| RQ1, Table 2 | 2,729 updates in 975 repositories; 1,015 contract-changing updates in 544 repositories; 37.2% [33.2, 41.0] | 04, "RQ1 prevalence (complete histories)", `rq1_prevalence.csv` |
| RQ1, Table 2 | 877 contract-changing updates analysed for co-change, 251 without a dependent file; co-change in the same commit and within five commits; 22.5% not followed (the interval in the paper is the complement of the co-change interval) | 04, "RQ1 co-change", `rq1.csv` |
| RQ1, Figure 1 | Co-change of dependent code by kind of update | 06, `fig_rq1_cochange.pdf` |
| RQ1 | Sensitivity with one update per pair of model hashes; models shared by up to 54 repositories | 04, `rq1.csv` (column `dedup`), "RQ3 snapshot" |
| RQ1, Threats | Unfollowed share by minimum repository size (22.3% to 30.6%) | 04, "Sensitivity to repository size" |
| RQ1 | Updates followed by fewer than five commits | 07, check 3 |
| RQ2, Figure 2 | Contract elements that change, and how often the code does not follow | 06, `fig_rq2_elements.pdf`; 04, `rq2.csv` |
| RQ2, Table 3 | Kinds of contract change; 351 2-D output changes, 337 of them in the last dimension only | 06, `rq2_kinds_table.tex`; 04, `rq2_kinds.csv`, "RQ2 2-D output changes" |
| RQ3, Table 4 | Checker precision 7/40 and misses 4/34 against the adjudicated labels; agreement and Cohen's kappa among the three raters | 04, "Checker accuracy", "Agreement", `agreement.csv` |
| RQ3 | Checker verdicts at the latest commit, weighted by stratum | 04, "RQ3 snapshot", `rq3.csv`, `rq3_dist.csv` |
| RQ3 | Persistence of flagged states (Kaplan-Meier) | 04, "Persistence of flagged states", "Kaplan-Meier" |
| Analysis | Stratum weights 1.19 (A), 4.19 (B), 33.83 (C) | 04, "RQ3 strata"; 07, check 1 |
| RQ3 | Open episodes that may have reached the 100-commit limit | 07, check 2 |

Running the whole pipeline from scratch (notebooks 01 to 03) repeats the mining. GitHub's search
index and the repositories themselves change over time, and some repositories may since have been
deleted or rewritten, so a new run will find a somewhat different set of repositories and versions.
In the study, notebook 02 processed the candidate list in lexicographic order and was stopped once
the go/no-go criterion fixed before the crawl (at least 100 contract-changing updates) had been
passed by a wide margin, and notebook 03 processed stratum A in full and strata B and C until a
cutoff fixed in advance. The included data are the outputs of those runs.

## Pipeline

1. **Discovery (01).** Two routes through the GitHub code search API: model files under Android asset
   paths, and Java/Kotlin files that name a model file or import an on-device runtime
   (`org.tensorflow.lite`, `com.google.ai.edge.litert`, `ai.onnxruntime`). Queries are split into
   file-size shards so that no shard exceeds the API's cap of 1,000 results.
2. **Model histories (02).** A blob-less clone of each candidate. Repositories without an
   `AndroidManifest.xml` and Java/Kotlin sources at the latest commit, and repositories with more than
   50 model paths, are excluded. Every commit that touches a `.tflite`, `.onnx` or `.task` file is
   listed, LFS objects of model paths are fetched, and the shape, element type and quantization of
   every input and output tensor are read from each version with the LiteRT interpreter or the ONNX
   graph.
3. **Co-change and checker (03).** For each update (a commit that changes the bytes of a model file),
   the Java/Kotlin files that name the model are the dependent files; the update is followed if one of
   them is modified in the same commit or in the next five commits. The checker (`src/contract_check.py`)
   compares the buffer sizes, resize targets, output arrays and label counts in the dependent code with
   the contract, at every model commit and at the latest commit, and flagged states are followed
   forward for up to 100 commits that touch the model or its dependent files. The notebook ends by
   drawing the labelling sample.
4. **Labelling.** The first author labelled the 80 cases from `labelling/labelling_sheet_blind.csv`
   following `labelling/codebook.md` and `labelling/rater_guide.md`, without access to the checker
   verdicts. Two LLMs labelled the same cases through their chat interfaces (05). Disagreements between
   the human and the GPT rater were re-examined and resolved by the first author.
5. **Analysis (04, 06, 07).** Exclusion of ten repositories of custom Android distributions, bootstrap
   intervals clustered by repository, stratum weights for the snapshot at the latest commit, Wilson
   intervals for the labelled sample, Kaplan-Meier estimates for persistence, and the figures.

## Data

### `data/`

| File | Content |
|---|---|
| `model_versions.csv` | One row per (repository, commit, model path): Git status, state (`ok`, `lfs_pointer`, `placeholder`, `unreadable`, `deleted`), SHA-256 and size of the bytes, and the contract as JSON |
| `sampling_frame.json` | Strata A and B, the stratum C sample (seed 2027) and the size of stratum C, as used by notebook 03 |
| `updates.csv` | One row per update covered by the co-change pass: previous and current commit, changed contract elements (`chg_*`), co-change in the same commit and within five commits, number of dependent files, checker verdict after the update |
| `states.csv` | Checker verdict per check (`chk_*`) at every model commit and at the latest commit (`state_kind` = `model_commit` or `head`). It also holds 949 single-version repositories processed in name order before the pass was organised into strata; notebook 04 leaves them out of the snapshot analysis |
| `episodes.csv` | Flagged states followed forward: start and end commit, resolution, whether resolved by a code or a model change, commits and time to the end |

Contracts are JSON objects of the form
`{"inputs": [{"shape": [1, 224, 224, 3], "dtype": "float32", "q": [scale, zero_point]}], "outputs": [...]}`.
For ONNX models, `dtype` is the ONNX element type code (1 = float32) and dimensions without a fixed
value are recorded as -1.

The model binaries and clones themselves are not redistributed; every model version is identified by
its repository, commit and path, and its SHA-256 lets a re-download be verified.

The raw outputs of the mining notebooks are not included because of their size and because the
tables above are derived from them without further filtering: the search hits and shard log of
notebook 01 (`code_hits.jsonl`, `shards_done.jsonl`, `shards_log.csv`, `repos_candidates.csv`), the
per-repository log of notebook 02 (`model_versions.jsonl`, of which `model_versions.csv` is the
deduplicated table) and the per-repository log of notebook 03 (`drift_results.jsonl`, of which
`updates.csv`, `states.csv` and `episodes.csv` are the deduplicated tables). They are available from
the authors on request.

### `labelling/`

| File | Content |
|---|---|
| `codebook.md` | Codebook v1.0, frozen before labelling |
| `rater_guide.md` | Decision procedure and edge rules given to the human rater |
| `labelling_sheet_blind.csv` | The 80 cases as shown to all raters (contract and code excerpts, no checker verdict) |
| `labelling_sample.jsonl` | The same cases with stratum and checker verdict |
| `labelling_excluded_no_code.jsonl` | The 20 sampled updates whose model no Java or Kotlin file names, removed from the sample |
| `human_labels.csv` | Labels of the human rater |
| `llm_prompts/batch_01.txt` ... `batch_08.txt` | Complete prompts given to the LLM raters, ten cases each |
| `llm_replies/answers_GPT.txt`, `answers_Claude.txt` | Raw replies of the two LLM raters |
| `llm_labels_A.jsonl`, `llm_labels_B.jsonl` | Parsed LLM labels (A = GPT, B = Claude), produced by notebook 05 |
| `adjudicated_labels.csv` | Labels of all three raters with their notes, and the final label of every case (`verdict`) after adjudication |

The LLM raters were GPT-6.2 Astra ("Medium" setting, ChatGPT app) and Claude Fable 5.2 ("Medium"
setting, Claude app), both used on 30 November 2026, each batch in a new conversation without chat
memory and with a single run per case.

## License

Code is released under the MIT license and data under CC BY 4.0 (see `LICENSE`). The code excerpts in
the labelling files come from public GitHub repositories and remain under the licenses of those
repositories.
