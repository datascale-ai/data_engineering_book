# P6 CoT and PRM Data Factory

This project builds a small, reproducible CoT reasoning dataset and PRM training dataset.

## Scope

The current implementation covers:

1. Project goals and task setting
   - Math and code reasoning tasks.
   - Final-answer validation and step-level process supervision.
2. Reasoning trace generation
   - CoT, scratchpad-style steps, positive/negative/repair traces.
   - Step labels for correct, incorrect, and repaired reasoning.
3. Automatic validation and scoring
   - Rule checks for math answers.
   - Execution and unit tests for code traces.
   - Reward bucket assignment.
4. PRM data organization
   - Step-level JSONL slices.
   - Train/val/smoke splits.
5. Experimental results and review
   - Outcome-only versus process supervision comparison.
   - Quality issues and reward-bucket diagnostics.
6. Extension directions
   - Can extend to science reasoning, table reasoning, and agent planning.

## Environment

Dedicated conda environment:

```bash
conda activate p6-prm
```

Environment files:

- `environment.yml`
- `environment.lock.yml`

Recommended creation commands:

```bash
conda env create -f environment.yml
conda env update -n p6-prm -f environment.lock.yml --prune
```

## Prepare the input files

The sampler reads the training splits of GSM8K and MBPP from the sibling project directory `../project_4_synth/data/`. It does not read the MATH dataset. Check for `gsm8k_train.jsonl` and `mbpp_train.jsonl` there before starting. To reproduce a prior run, reuse its input files and record their SHA-256 hashes. A fresh download may differ.

If both files are absent, use a separate environment with Hugging Face `datasets` installed and network access. From `code/zh/project_6_prm_data/`, run the following commands. The downloader writes both files into the current directory and overwrites existing copies. Preserve any existing input first.

```bash
cd ../project_4_synth/data
python download_data.py
cd ../../project_6_prm_data
```

Return to the P6 environment. On Windows with a legacy console encoding, set `$env:PYTHONUTF8='1'` in PowerShell before running the scripts so child processes also use UTF-8. After sampling, check `domain_distribution` in `data/processed/task_spec.json`. The sampler takes up to 24 math problems with a final answer and at least two reasoning steps, and up to 12 programming tasks with at least two tests. The reported 108 traces assume all 36 seeds are present.

### Reference run for Section 14.3

The independent check used Python 3.12.13 and the following training splits in file order. The download script above follows each dataset's default revision. To repeat this check, set the `revision` argument in the two `load_dataset` calls in a local copy of the downloader, using the full commit IDs below. Run the copy from the same data directory.

| Dataset | Configuration | Revision | Rows |
| --- | --- | --- | ---: |
| [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main) | main | `740312add88f781978c0658806c59bc2815b9866` | 7,473 |
| [google-research-datasets/mbpp](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c/full) | full | `4bb6404fdc6cacfda99d4ac4205087b89d32030c` | 374 |

The check converted the training Parquet files directly to JSONL. After running the steps below, group `data/processed/validated_traces.jsonl` by `trace_type` and count records with `validation_passed` set to true. The run produced 36 positive, 36 repair, and one negative pass (`code_605_negative`). The two additional inputs discussed in Section 14.3 were tested separately and do not enter the reported rates.

## Recommended Run Order

```bash
python src/sampler.py
python src/generate_traces.py
python src/validate_and_score.py
python src/prepare_prm_data.py
python src/evaluate_prm.py
python src/run_p6_checks.py
```

## Main Outputs

- `data/processed/seed_pool.jsonl`
- `data/processed/task_spec.json`
- `data/processed/cot_traces.jsonl`
- `data/processed/trace_summary.json`
- `data/processed/validated_traces.jsonl`
- `data/processed/step_rewards.jsonl`
- `data/processed/validation_summary.json`
- `data/training/prm_step_dataset.jsonl`
- `data/training/train.jsonl`
- `data/training/val.jsonl`
- `data/training/smoke_test.jsonl`
- `data/training/training_manifest.json`
- `data/reports/p6_report.md`
- `data/reports/p6_metrics.json`
- `data/reports/p6_test_results.json`
- `data/reports/p6_test_report.md`


## Repository Smoke Test

From the repository root, run this project's smoke check through the unified runner:

```bash
python scripts/run_all_project_smoke_tests.py --project P6
```

Expected output: a `P6: PASS` or `P6: FAIL` line plus a report in `smoke_reports/` with the failing command and stderr when a check cannot complete.
