# Audit fuzzy deduplication with NeMo Curator

Can the document Curator keeps replace the one it would remove? In the [example pair](example_pairs/pairs.jsonl), two exhibition notices differ by one date. The keeper says June 21. The removal candidate says June 24. The audit checks whether dropping the second notice would lose information.

## Try one pair

Run from the repository root with [Curator installed from this checkout](../../../fern/versions/main/pages/get-started/installation.mdx) and the `sdg_cpu` extra for Data Designer. Use an OpenAI-compatible endpoint that supports JSON Schema and request seeds without requiring an API key. Set the URL below and, if needed, change `models[0].model` in the [judge config](judge_config/fuzzy_pair_judge.yaml) to the ID served by your endpoint.

```bash
DEMO="$PWD/tutorials/eval/dedup"
OUT="$PWD/output/dedup_eval"
JUDGE_ENDPOINT=http://localhost:8000/v1

python "$DEMO/4_run_llm_judge.py" \
  --endpoint "$JUDGE_ENDPOINT" \
  --input-path "$DEMO/example_pairs" \
  --output-path "$OUT/judged_pairs"

python "$DEMO/5_analyze_results.py" \
  --judge-output-path "$OUT/judged_pairs" \
  --disagreements-output "$OUT/disagreements.jsonl"
```

Open a JSONL file under `judged_pairs/` and look at `retention_decision.a_can_replace_b`. A `no` means the judge found information in B that A would lose. In this example, check whether the cited passages under `ab` and `ba` identify the two dates. [Step 5](5_analyze_results.py) writes conclusive disagreements to `disagreements.jsonl` for inspection.

To try your own pairs, point `--input-path` at a directory of JSONL files with the [same fields](example_pairs/pairs.jsonl). Use fresh output directories and absolute paths visible to every Ray worker. Step 4 reads each file as one Data Designer batch and writes one output file per batch. If you supply your own files, split large files before running Step 4.

## Follow the pair through Curator

[Step 4](4_run_llm_judge.py) builds a single `Pipeline` from Curator stages. The pair stays on one row throughout.

| Stage | What it does for the two notices |
| --- | --- |
| `JsonlReader` and `AddId` | Read one file per task and assign a unique row ID even if the same pair occurs twice. |
| `Modify` | Align the texts once. One changed line selects the `single_local_edit` rubric. Prepare both displays with the same seed. |
| `DataDesignerStage` for AB | Show June 21 first and June 24 second. Save the answer and finish reason in `ab`. |
| `DataDesignerStage` for BA | Show June 24 first and June 21 second. Save the answer and finish reason in `ba`. |
| `Modify` | Verify cited passages, map both answers to the original A and B, and reconcile each replacement direction. |
| `JsonlWriter` or `ParquetWriter` | Write the input fields and `retention_decision`. Use `--output-format parquet` for Parquet. |

The [alignment](content_retention/alignment.py) selects one rubric for both displays. All four rubrics use the same [pair template](judge_config/pair.jinja).

- [General](judge_config/general.jinja) asks what each document contributes.
- [Local edit](judge_config/single_local_edit.jinja) checks each changed passage.
- [Catalog or form](judge_config/catalog_form.jinja) distinguishes routine fields from substantive changes.
- [Separate prose passages](judge_config/separate_prose_passages.jinja) checks coverage across passages.

Curator's `build_config_builder` configures the model and provider. Step 4 adds a [custom Data Designer column](content_retention/routed.py) for each display because the seed varies by pair and the response schema must allow only that display's citation IDs. The [evidence check](content_retention/evidence.py) uses the same IDs to validate the reply. With `keep_failed_rows=True`, Curator restores a dropped row by `pair_row_id` and preserves the other display's answer.

In the [judge config](judge_config/fuzzy_pair_judge.yaml), `execution.stages` sets eight workers per display. Ray Data can fuse the stages into one pool. `max_parallel_requests` limits requests per model client. To repeat the evaluation with fresh seeds, set `seed_round` to another positive integer. The default is 1.

### How Step 4 keeps the evidence with each answer

The intermediate `orders` dictionary groups both prompts and their citation lists with the pair's seed and rubric. The number of passages varies by pair. Nested lists keep one row per pair without a column for every possible citation.

The writer saves the input fields and `retention_decision`. Read both replacement directions directly from that object, then inspect `ab` or `ba` for the corresponding judgment and cited passages. Parsing the JSONL row once gives you all those fields.

The judge uses `acompletion()` to check `finish_reason`. A reply cut short by a token limit can still be valid JSON. Step 4 treats any finish reason other than `stop` as unresolved. In Data Designer 1.0.1, `agenerate()` omits this field, and `acompletion()` expects messages with `to_dict()` and `replay_data`. [`TextMessage`](content_retention/routed.py) supplies both for plain text without importing Data Designer's internal message class.

### When a covered passage changes the decision

The `single_local_edit` rubric applies one additional [retention rule](content_retention/evidence.py). Even when the model labels a passage `covered`, Step 4 keeps it as evidence to retain that document if all of the following hold.

- The model returned `review: false` and that document has no retained evidence yet.
- The passage contains sentence-ending punctuation and does not start with `#` after trimming whitespace.
- At least 90% of its letters belong to one recognized writing system, with at least 35 letters for Latin or 12 for another recognized script.
- The other document has no letters in that writing system and meets the letter minimum for a different one.

The model's `covered` label stays in `judgment`. Look for `body_script_coverage:<span_id>:<script>` in that display's `primary_evidence.audit_notes` to see when the rule affected the decision.

## Read the report

[Step 5](5_analyze_results.py) counts each pair once within its `pair_type`. AB and BA are two displays of the same pair. Step 4 maps both answers back to the original documents and reconciles each replacement direction separately.

| Pair type | `duplicate` | `not_duplicate` |
| --- | --- | --- |
| `keeper_removed` | A (the keeper) can replace B | A cannot replace B |
| `all_pairwise`, `cross_group_sample` | At least one direction is `yes` | Both directions are `no` |

For example, a `keeper_removed` pair with `a_can_replace_b: no` and `b_can_replace_a: order_inconsistent` counts as `not_duplicate`. Only the keeper's ability to replace the removal candidate matters.

If neither verdict applies, the pair needs review (`order_inconsistent` or `unresolved`). Blank or null text on either side always sends a pair to review (`source_truncated: true`). Step 5 counts it in `num_truncated` and excludes it from the `decision_*` counts.

- **Review rate** is `num_for_review / num_pairs`. All remaining pairs count toward `num_decided`.
- **Disagreement rate** is `num_disagreements / num_decided`, or `NaN` if no pairs were decided. For pairs Step 3 labeled as duplicates, the report shows `judge_says_not_duplicate_rate`. For cross-group samples it shows `judge_says_duplicate_rate`.

For example, if two of four pairs need review and one of the two decided pairs disagrees with `expected_duplicate`, both rates are 50%. Only that disagreement goes to `disagreements.jsonl`. Inspect its evidence before treating it as a deduplication error.

## Build pairs from Common Crawl

To create a dataset like the example, use a GPU environment with the `text_cuda12` extra and network access. Run these commands from the repository root. Steps 2 and 3 must read the same corpus with the same file type and block size so Curator can replay the document IDs.

```bash
DEMO="$PWD/tutorials/eval/dedup"
OUT="$PWD/output/dedup_eval"

python "$DEMO/1_data_prep.py" \
  --download-dir "$OUT/warcs" --output-path "$OUT/corpus"

python "$DEMO/2_run_fuzzy_dedup.py" \
  --input-path "$OUT/corpus" --cache-dir "$OUT/cache" --output-dir "$OUT/fuzzy_ids"

python "$DEMO/3_build_pair_dataset.py" \
  --input-path "$OUT/corpus" --cache-dir "$OUT/cache" \
  --fuzzy-output-dir "$OUT/fuzzy_ids" --output-path "$OUT/pairs"
```

[Step 1](1_data_prep.py) uses `CommonCrawlDownloadExtractStage`. [Step 2](2_run_fuzzy_dedup.py) runs `FuzzyDeduplicationWorkflow(perform_removal=False)` so the original documents remain available. [Step 3](3_build_pair_dataset.py) joins the text to the group labels and uses Ray Data to write JSON Lines in parallel. Ray uses the `.json` extension for these files. Use `"$OUT/pairs"` as the input to Step 4.

Step 3 writes 16 pairs per file by default. The last file may contain fewer pairs. Each file becomes one judge batch in Step 4, so tune the batch size with `--pairs-per-file` in Step 3.

| Step 3 `--pair-strategy` | Pairs to audit | `expected_duplicate` |
| --- | --- | --- |
| `keeper_removed` (default) | Keeper and each removal candidate in its group | `true` |
| `all_pairwise` | All pairs within each group, sampling up to 50 pairs for groups larger than 200 | `true` |
| `cross_group_sample` | Documents from different groups to check for missed duplicates | `false` |

## Serve the model locally

To have Curator start Dynamo, install the `inference_server` extra and omit `--endpoint`. The [config](judge_config/fuzzy_pair_judge.yaml) uses `Qwen/Qwen3.8-27B-FP8`, FP8 quantization and `max_model_len: 131072` for both full documents and their evidence. Adjust `num_replicas` and `tensor_parallel_size` for your GPUs. The defaults use eight replicas on one GPU each.

## Run on a Ray cluster

For a distributed job, make the tutorial importable on each worker and use a reachable endpoint.

```bash
ray job submit --address "$RAY_API_SERVER_ADDRESS" --working-dir tutorials/eval/dedup -- \
  python 4_run_llm_judge.py --endpoint "$JUDGE_ENDPOINT" --input-path /shared/pairs --output-path /shared/judgments
```
