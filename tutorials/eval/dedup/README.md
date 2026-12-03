# Fuzzy dedup evaluation example

Fuzzy deduplication groups near-duplicate documents and picks one "keeper" per group, removing the rest. This example checks whether those decisions were actually correct, by having an LLM judge look at the pairs of documents fuzzy dedup grouped together (and some it didn't) and render its own verdict on whether they're really duplicates. It doesn't change fuzzy dedup itself -- it's a way to audit and spot-check the decisions a completed fuzzy dedup run already made.

Treat disagreements between the LLM judge and fuzzy dedup as candidates for manual review.

## Pipeline

The content-retention workflow has six steps. The judge command runs steps 4 and 5 together.

**1. `1_data_prep.py`** downloads and extracts a Common Crawl sample with jusText. This just gets you a realistic corpus to run fuzzy dedup against -- Common Crawl pages are full of real near-duplicate content (cookie notices, legal boilerplate, syndicated articles), which is exactly the kind of thing this eval is meant to check.

**2. `2_run_fuzzy_dedup.py`** runs `FuzzyDeduplicationWorkflow` in identification-only mode: it groups near-duplicate documents and decides which one to keep in each group, but doesn't actually delete anything. Its output -- duplicate groups and removal decisions -- is what the rest of the pipeline evaluates.

**3. `3_build_pair_dataset.py`** turns fuzzy dedup's output into a dataset of document *pairs*, since that's the unit the LLM judge reasons about ("are these two documents duplicates?") rather than whole groups. Pick one of three `--pair-strategy` values depending on what you want to check:

- `keeper_removed` -- pairs the document fuzzy dedup kept with each document it removed from that group. This is the core check: "was this removal decision correct?"
- `all_pairwise` -- pairs every document in a group with every other document in that group, including removed-vs-removed pairs `keeper_removed` skips. More expensive, but also catches cases where fuzzy dedup grouped two documents together that shouldn't have been in the same group at all. Groups larger than `--max-group-size` (default 200) are not expanded to every pair; instead `--oversized-group-pairs` (default 50) random pairs are sampled from each.
- `cross_group_sample` -- samples pairs of documents from *different* groups, i.e. pairs fuzzy dedup did **not** treat as duplicates. This checks the opposite failure mode: documents that should have been grouped together but weren't (missed duplicates).

Run the script once per strategy you want to evaluate, each with its own `--output-path`. Every pair is labeled `expected_duplicate=true` (for `keeper_removed`/`all_pairwise`) or `false` (for `cross_group_sample`) -- this is fuzzy dedup's original decision, and step 6 later checks the judge's verdict against it.

**4. Align spans and prepare evidence in [`content_retention/prepare_evidence.py`](content_retention/prepare_evidence.py).** From the original texts in step 3, this module selects a rubric, aligns changed lines, assigns citation IDs and character offsets, and prepares short quotes with passages from the opposite text. Step 5 calls this module for each display order.

**5. Judge replacement with `5_run_llm_judge.py`.** A Data Designer custom column calls the judge once per display order with that order’s citation IDs and seed. The stage validates each answer against its original text and marks a failed or missing order as `unresolved`, retaining the input pair. It writes one `retention_decision` per pair, with `a_can_replace_b` and `b_can_replace_a` reconciled in the original A/B orientation. The `ab` and `ba` records retain the individual judgments and hashes of the prepared requests. Their `primary_evidence_json` values contain the parsed model evidence in that display order, audit notes, finish reason, and dataset name for follow-up review. Set the FP8 model path and serving resources in `judge_config/content_retention.yaml`, or pass `--endpoint` with a compatible service's base URL ending in `/v1`.

**6. `6_analyze_results.py`** compares the first-pass decision with the `expected_duplicate` label from step 3. For `keeper_removed` pairs, it checks whether keeping A covers B. It reports order disagreements and unresolved pairs separately and can write disagreements to JSONL for manual review.

**Prerequisites.** Step 1 needs network access to Common Crawl. Steps 2 and 3 need the GPU stages (RAPIDS/cuGraph) that `FuzzyDeduplicationWorkflow` uses for MinHash, LSH, and connected components. Step 5 needs GPUs to serve the judge model or an existing compatible endpoint.

## Quick start

```bash
# Step 1: download & extract a Common Crawl sample.
python tutorials/eval/dedup/1_data_prep.py \
  --download-dir output/dedup_eval/cc_warcs \
  --output-path output/dedup_eval/raw_corpus

# Step 2: fuzzy dedup identification.
python tutorials/eval/dedup/2_run_fuzzy_dedup.py \
  --input-path output/dedup_eval/raw_corpus \
  --input-filetype jsonl \
  --cache-dir output/dedup_eval/fuzzy_cache \
  --output-dir output/dedup_eval/fuzzy_ids

# Step 3: build the labeled pair dataset. Choose one --pair-strategy (see
# above), and make sure --input-path/--input-filetype/--input-blocksize
# match step 2 exactly.
python tutorials/eval/dedup/3_build_pair_dataset.py \
  --input-path output/dedup_eval/raw_corpus \
  --input-filetype jsonl \
  --cache-dir output/dedup_eval/fuzzy_cache \
  --fuzzy-output-dir output/dedup_eval/fuzzy_ids \
  --output-path output/dedup_eval/keeper_removed_pairs_raw \
  --pair-strategy keeper_removed

# Steps 4 and 5: prepare evidence and judge each pair.
# Set the FP8 model path and GPU settings in judge_config/content_retention.yaml.
python tutorials/eval/dedup/5_run_llm_judge.py \
  --input-path output/dedup_eval/keeper_removed_pairs_raw \
  --output-path output/dedup_eval/judged_pairs

# Step 6: summarize the results, and write disagreeing pairs out for
# manual review.
python tutorials/eval/dedup/6_analyze_results.py \
  --judge-output-path output/dedup_eval/judged_pairs \
  --disagreements-output output/dedup_eval/disagreements.jsonl
```

Use the Step 5 Python command above when the driver and all Ray workers can read the tutorial at the same absolute path, as in a local checkout. Otherwise, submit Step 5 from the repository root with `--working-dir` so Ray distributes the tutorial code and templates to the workers. Set `RAY_API_SERVER_ADDRESS` to the running cluster's dashboard URL (for example, `http://ray-head:8265`). Use absolute paths on shared storage for the input, output, and optional checkpoint.

```bash
ray job submit --address "$RAY_API_SERVER_ADDRESS" --working-dir tutorials/eval/dedup -- \
  python 5_run_llm_judge.py \
    --input-path /shared/dedup_eval/keeper_removed_pairs_raw \
    --output-path /shared/dedup_eval/judged_pairs \
    --checkpoint-path /shared/dedup_eval/checkpoints/step5
```

## Files

### Data and pair preparation

- `1_data_prep.py` -- downloads and extracts a Common Crawl sample with jusText.
- `2_run_fuzzy_dedup.py` -- runs `FuzzyDeduplicationWorkflow(perform_removal=False)`.
- `3_build_pair_dataset.py` -- builds labeled document pairs from fuzzy dedup's groups and removal decisions, using the per-strategy code in `build_pairs/`.

### Tutorial entry points

| File | Purpose |
|---|---|
| [`5_run_llm_judge.py`](5_run_llm_judge.py) | Runs the main judge on the original pairs and writes results using Curator. The legacy rubric is still available through its YAML configuration. |
| [`6_analyze_results.py`](6_analyze_results.py) | Reads the new `retention_decision` column and reports disagreement with the original fuzzy-dedup decision. It also reads the legacy `relation_type` results. |
| [`README.md`](README.md) | Describes the six-step flow, the combined Step 4 and 5 command, and the output used by Step 6 or later review. |

### Content Retention Judge modules

| File | Purpose |
|---|---|
| [`content_retention/__init__.py`](content_retention/__init__.py) | Declares the Python package loaded by the tutorial and its workers. |
| [`content_retention/prepare_evidence.py`](content_retention/prepare_evidence.py) | Implements Step 4. Chooses a rubric from the original texts, aligns changed lines, and prepares citation IDs, character offsets, and counterpart excerpts. |
| [`content_retention/engine.py`](content_retention/engine.py) | Renders prompts, builds each order’s citation-bound request, and audits the returned evidence. |
| [`content_retention/evidence.py`](content_retention/evidence.py) | Restricts the response schema to this pair’s citation IDs, validates the citations and response fields, and maps the keep decision back to replacement directions. |
| [`content_retention/stage.py`](content_retention/stage.py) | Runs A/B and B/A through `DataDesignerStage`, reconciles the two orders, and writes the combined decision with both order-specific evidence records. |

### Prompt templates

| File | Purpose |
|---|---|
| [`content_retention/frozen/system.jinja`](content_retention/frozen/system.jinja) | System rubric for pairs with separate prose passages. |
| [`content_retention/frozen/pair.jinja`](content_retention/frozen/pair.jinja) | Pair layout for that rubric, including aligned change groups. |
| [`content_retention/frozen/shared_pair.jinja`](content_retention/frozen/shared_pair.jinja) | Shared pair layout for the catalog, general, and single-local-edit rubrics. |
| [`content_retention/profiles/catalog/frozen/system.jinja`](content_retention/profiles/catalog/frozen/system.jinja) | Rubric for catalog fields and forms. |
| [`content_retention/profiles/general/frozen/system.jinja`](content_retention/profiles/general/frozen/system.jinja) | General content-retention rubric. |
| [`content_retention/profiles/local/frozen/system.jinja`](content_retention/profiles/local/frozen/system.jinja) | Rubric for a pair with a single local change. |

### Response schemas and configuration

| File | Purpose |
|---|---|
| [`content_retention/frozen/response_format.json`](content_retention/frozen/response_format.json) | Structured response schema for the separate-prose rubric. |
| [`content_retention/profiles/catalog/frozen/response_format.json`](content_retention/profiles/catalog/frozen/response_format.json) | Structured response schema for the catalog/form rubric. |
| [`content_retention/profiles/general/frozen/response_format.json`](content_retention/profiles/general/frozen/response_format.json) | Structured response schema for the general rubric. |
| [`content_retention/profiles/local/frozen/response_format.json`](content_retention/profiles/local/frozen/response_format.json) | Structured response schema for the single-local-edit rubric. |
| [`content_retention/frozen/inference.json`](content_retention/frozen/inference.json) | Model ID, decoding settings, and seed namespace used to build the reference requests. |
| [`judge_config/content_retention.yaml`](judge_config/content_retention.yaml) | Model weights path and resources for the Curator model service. |

## Legacy span-based workflow

**Legacy step 4.** Run [`4_span_alignment.py`](4_span_alignment.py) on the step 3 pairs to reproduce the old main judge or supply input to the span-based critics. It adds `semantic_diff` and `truncated` for a configurable text window. The critics use the shared and unique span IDs, offsets, and completeness flags in that packet.

Pass the output to `5_run_llm_judge.py --judge-config tutorials/eval/dedup/judge_config/fuzzy_pair_judge.yaml` to produce the `pair_semantic_judgment` scores expected by the coverage critic. Step 6 can still summarize those results using `relation_type` and the existing corrections for identical text and invalid containment.
