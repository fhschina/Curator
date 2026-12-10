# Fuzzy dedup evaluation example

Fuzzy deduplication groups near-duplicate documents and picks one "keeper" per group, removing the rest. This example checks whether those decisions were actually correct, by having an LLM judge look at the pairs of documents fuzzy dedup grouped together (and some it didn't) and render its own verdict on whether they're really duplicates. It doesn't change fuzzy dedup itself -- it's a way to audit and spot-check the decisions a completed fuzzy dedup run already made.

Treat disagreements between the LLM judge and fuzzy dedup as candidates for manual review.

## Pipeline

The content-retention judge reads the raw Step 3 pairs. Evidence preparation and inference run together in Step 5.

**1. `1_data_prep.py`** downloads and extracts a Common Crawl sample with jusText. This just gets you a realistic corpus to run fuzzy dedup against -- Common Crawl pages are full of real near-duplicate content (cookie notices, legal boilerplate, syndicated articles), which is exactly the kind of thing this eval is meant to check.

**2. `2_run_fuzzy_dedup.py`** runs `FuzzyDeduplicationWorkflow` in identification-only mode: it groups near-duplicate documents and decides which one to keep in each group, but doesn't actually delete anything. Its output -- duplicate groups and removal decisions -- is what the rest of the pipeline evaluates.

**3. `3_build_pair_dataset.py`** turns fuzzy dedup's output into a dataset of document *pairs*, since that's the unit the LLM judge reasons about ("are these two documents duplicates?") rather than whole groups. Pick one of three `--pair-strategy` values depending on what you want to check:

- `keeper_removed` -- pairs the document fuzzy dedup kept with each document it removed from that group. This is the core check: "was this removal decision correct?"
- `all_pairwise` -- pairs every document in a group with every other document in that group, including removed-vs-removed pairs `keeper_removed` skips. More expensive, but also catches cases where fuzzy dedup grouped two documents together that shouldn't have been in the same group at all. Groups larger than `--max-group-size` (default 200) are not expanded to every pair; instead `--oversized-group-pairs` (default 50) random pairs are sampled from each.
- `cross_group_sample` -- samples pairs of documents from *different* groups, i.e. pairs fuzzy dedup did **not** treat as duplicates. This checks the opposite failure mode: documents that should have been grouped together but weren't (missed duplicates).

Run the script once per strategy you want to evaluate, each with its own `--output-path`. Every pair is labeled `expected_duplicate=true` (for `keeper_removed`/`all_pairwise`) or `false` (for `cross_group_sample`) -- this is fuzzy dedup's original decision, and step 6 later checks the judge's verdict against it.

**4–5. Prepare evidence and judge each pair.** Step 5 labels passages from the two source documents and shows the complete extracts in both A/B and B/A order. Every pair uses the same system prompt, document template and two native judge scores. Each score states what removing that side would lose. A protected contribution must cite a displayed passage from that side. The model configuration supplies the same seed to every request. The YAML entry `retention_judge` names the native judge column whose answers the tutorial combines. A custom judge configuration without that entry runs the standard workflow on its input rows.

The tutorial checks the citations and maps both judgments back to the original document order. Agreeing answers produce `yes` or `no` for each replacement direction. Opposing answers produce `order_inconsistent`. A missing or invalid judgment produces `unresolved`. Step 5 writes one record per input pair and includes both answers in `retention_decision`. It also accepts pairs that have passed through the optional Step 4 span-alignment script.

**6. Analyze the decisions.** For `keeper_removed` pairs, Step 6 checks whether the keeper can replace the removed document. For either of the other strategies, coverage in either direction qualifies as a duplicate. The report includes unresolved pairs and display-order disagreements. The disagreements JSONL includes the evidence for manual review. Step 6 also reads previously saved judge outputs.

**Prerequisites.** Step 1 needs network access to Common Crawl. Steps 2 and 3 use the GPU stages for fuzzy deduplication. Step 5 needs GPUs to serve the judge model or an existing compatible model endpoint.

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

# Step 5: judge each pair. First edit judge_config/fuzzy_pair_judge.yaml --
# set models[0].model to a local model path or HF repo id, and size
# num_replicas/tensor_parallel_size to your GPUs.
python tutorials/eval/dedup/5_run_llm_judge.py \
  --input-path output/dedup_eval/keeper_removed_pairs_raw \
  --output-path output/dedup_eval/judged_pairs

# Step 6: summarize the results, and write disagreeing pairs out for
# manual review.
python tutorials/eval/dedup/6_analyze_results.py \
  --judge-output-path output/dedup_eval/judged_pairs \
  --disagreements-output output/dedup_eval/disagreements.jsonl
```

## Files

- `1_data_prep.py` -- downloads and extracts a Common Crawl sample with jusText.
- `2_run_fuzzy_dedup.py` -- runs `FuzzyDeduplicationWorkflow(perform_removal=False)`.
- `3_build_pair_dataset.py` -- builds labeled document pairs from fuzzy dedup's groups and removal decisions, using the per-strategy code in `build_pairs/`.
- `4_span_alignment.py` -- diffs each pair's visible text into `SHARED`/`A_ONLY`/`B_ONLY` spans for the judge.
- `judge_config/fuzzy_pair_judge.yaml`, `judge_config/system.jinja`, `judge_config/pair.jinja` -- the LLM judge config for step 5, the shared content-retention rubric.
- `5_run_llm_judge.py` -- runs the native score-based judge between the two tutorial stages in `retention.py`. Pass `--endpoint` with a base URL ending in `/v1` to reuse a running model.
- `6_analyze_results.py` -- buckets the judge's verdicts and reports disagreement rates against fuzzy dedup's decisions.

For a distributed Ray job, make the tutorial importable on each worker. For example, from the repository root:

```bash
ray job submit --address "$RAY_API_SERVER_ADDRESS" --working-dir tutorials/eval/dedup -- \
  python 5_run_llm_judge.py --input-path /shared/pairs --output-path /shared/judgments
```
