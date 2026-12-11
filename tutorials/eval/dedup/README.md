# Fuzzy dedup evaluation example

Fuzzy deduplication groups near-duplicate documents and picks one "keeper" per group, removing the rest. This example checks whether those decisions were actually correct, by having an LLM judge look at the pairs of documents fuzzy dedup grouped together (and some it didn't) and render its own verdict on whether they're really duplicates. It doesn't change fuzzy dedup itself -- it's a way to audit and spot-check the decisions a completed fuzzy dedup run already made.

Treat disagreements between the LLM judge and fuzzy dedup as candidates for manual review.

## Pipeline

The content-retention judge reads the raw Step 3 pairs. Evidence preparation and inference run together in Step 4.

**1. `1_data_prep.py`** downloads and extracts a Common Crawl sample with jusText. This just gets you a realistic corpus to run fuzzy dedup against -- Common Crawl pages are full of real near-duplicate content (cookie notices, legal boilerplate, syndicated articles), which is exactly the kind of thing this eval is meant to check.

**2. `2_run_fuzzy_dedup.py`** runs `FuzzyDeduplicationWorkflow` in identification-only mode: it groups near-duplicate documents and decides which one to keep in each group, but doesn't actually delete anything. Its output -- duplicate groups and removal decisions -- is what the rest of the pipeline evaluates.

**3. `3_build_pair_dataset.py`** turns fuzzy dedup's output into a dataset of document *pairs*, since that's the unit the LLM judge reasons about ("are these two documents duplicates?") rather than whole groups. Pick one of three `--pair-strategy` values depending on what you want to check:

- `keeper_removed` -- pairs the document fuzzy dedup kept with each document it removed from that group. This is the core check: "was this removal decision correct?"
- `all_pairwise` -- pairs every document in a group with every other document in that group, including removed-vs-removed pairs `keeper_removed` skips. More expensive, but also catches cases where fuzzy dedup grouped two documents together that shouldn't have been in the same group at all. Groups larger than `--max-group-size` (default 200) are not expanded to every pair; instead `--oversized-group-pairs` (default 50) random pairs are sampled from each.
- `cross_group_sample` -- samples pairs of documents from *different* groups, i.e. pairs fuzzy dedup did **not** treat as duplicates. This checks the opposite failure mode: documents that should have been grouped together but weren't (missed duplicates).

Run the script once per strategy you want to evaluate, each with its own `--output-path`. Every pair is labeled `expected_duplicate=true` (for `keeper_removed`/`all_pairwise`) or `false` (for `cross_group_sample`) -- this is fuzzy dedup's original decision, and step 5 later checks the judge's verdict against it.

**4. Prepare evidence and judge each pair.** Step 4 takes the full documents from Step 3. With `rubric: auto`, it selects one rubric from the original A/B pair and uses it for both display orders. General asks for a protected contribution on each side. Local checks classify every changed passage. Catalog and form checks distinguish routine fields from substantive differences. Prose checks look for five types of contribution on each side.

The single `pair.jinja` displays both full documents followed by their difference passages. For prose it groups passages by nearby matching lines and includes available counterpart excerpts. Each rubric keeps its own system instructions and model response schema. Step 4 binds the passage IDs and a per-pair seed before calling the configured Data Designer model. Set `rubric: general` in the YAML to force the general rubric. The optional positive `seed_round` (default 1) selects another matched seed for both display orders.

Step 3 supplies the saved text without extraction-completeness metadata. For nonempty text without a recognized label, the prompt says `completeness not recorded` and the judge evaluates the available text. An explicit `complete` or `complete saved extraction` label confirms completeness. Empty text, a `truncated…` label, `incomplete`, or `missing` marks the pair as incomplete. Both display orders share that flag when building the response schema and checking the answer. A conclusive answer on an incomplete pair is flagged for review.

After validating the original model reply, Step 4 writes the same JSON shape to `retention_decision.ab.judgment` and `retention_decision.ba.judgment`. Each contains `review` and the displayed sides `a` and `b`, each with a `reading` and an `evidence` list of `kind`, `span_id`, and `claim`. A missing or invalid reply has a null judgment and audit errors. Both replacement directions are mapped back to the original documents. Matching answers produce `yes` or `no`, opposite answers produce `order_inconsistent`, and a missing or indeterminate direction produces `unresolved`. By default Step 4 writes one result per input pair.

**5. Analyze the decisions.** For `keeper_removed` pairs, Step 5 checks whether the keeper can replace the removed document. For either of the other strategies, coverage in either direction qualifies as a duplicate. The report includes unresolved pairs and display-order disagreements. The disagreements JSONL includes the evidence for manual review. Step 5 also reads previously saved judge outputs.

**Prerequisites.** Step 1 needs network access to Common Crawl. Steps 2 and 3 use the GPU stages for fuzzy deduplication. Step 4 needs GPUs to serve the judge model or an existing compatible model endpoint.

## How Step 4 judges a one-line change

The judge in #2426 asked whether keeping A preserves the content of B, and vice versa. Step 4 asks the same two questions. It now chooses the evidence to request for each pair and checks whether the answers agree when the documents switch places.

In evaluation pair `H4-0044`, two French product listings differ on one line. A says `*La vente débute le 21/06/2025` and B says `*La vente débute le 24/06/2025`. All other lines match. With `rubric: auto`, the tutorial compares the lines in both orders and finds one line replaced by one line. That selects `single_local_edit` for both requests. The local rubric asks the model to classify every changed passage and explain what would be lost by dropping it.

In the first evaluation round, the model returned these checks in its local `span_checks` format. The IDs refer to the sides **as displayed** in each request.

| Documents shown | `A1` (first document) | `B1` (second document) |
| --- | --- | --- |
| A, then B | `retain` the June 21 start date | `retain` the June 24 start date |
| B, then A | `retain` the June 24 start date | `retain` the June 21 start date |

Step 4 verifies each cited passage against its source and copies its role, ID and claim into the common evidence JSON. It maps the second answer back to the original document order before combining the two judgments. Keeping only A would lose June 24, and keeping only B would lose June 21. Both orders agree on each direction, so the pair gets `a_can_replace_b: no` and `b_can_replace_a: no`. If the orders give opposite answers on a direction, that direction gets `order_inconsistent`.

The local rubric can also protect a passage the model marked `covered`. This applies when `review` is false and that side has no retained evidence yet. The span must contain sentence-ending punctuation, must not start with `#` after trimming whitespace, and must have at least 90% of its letters in one recognized writing system. The minimum is 35 letters for Latin or 12 for another recognized script. The opposite document must have zero letters in that script and meet the letter minimum for another script. When those conditions hold, the audit adds the passage as evidence to keep that side and records `body_script_coverage:<span_id>:<script>`. The saved model judgment still shows its original `covered` label.

**Where Curator fits.** Step 4 uses the Curator workflow's public configuration and pipeline builders for reading pairs, running Data Designer and writing results. The tutorial inserts preparation before inference and reconciliation before the writer. Each display carries a row ID and its source columns. When inference omits a display, the judge stage joins the generated columns back to the input rows by ID.

**Score filters.** Curator's YAML score filters can target a judge and score explicitly listed in `execution.stages[].judges[].scores`. The routed configurations, including `rubric: auto` and `rubric: general`, use `judges: []` and add their judgment column at runtime. A YAML score filter targeting that column fails configuration validation. In a native retention configuration with declared scores, filtering out one display preserves the surviving answer and marks both replacement directions `unresolved`. Filtering out both displays excludes the pair.

| Routed stage | Columns read | Columns written |
| --- | --- | --- |
| Prepare orders | `text_a`, `text_b`, and optional `pair_id`, `document_a_completeness`, `document_b_completeness` | `order_row_id`, `source_truncated`, `judge_request`, `citation_map`, `source_profile`, and a `source__` copy of every input column |
| Judge | `order_row_id`, `judge_request` | The configured judge column (default `judgment`) alongside the input columns |
| Combine orders | `order_row_id`, `source_truncated`, the judge column, `judge_request`, `citation_map`, `source_profile`, and `source__` columns including both original texts | Original input columns restored by name, plus `retention_decision` |

With `judges: []`, the YAML must name the routed `retention_judge`, `rubric`, `seed_namespace`, prompt and schema paths, and the excerpt guide (inline or by path). A native configuration instead lists its judges in the execution stages.

The four rubrics use one Data Designer column to pass the selected response schema and the pair's seed to the model. Changing the YAML's `seed_namespace` changes the derived seeds. The `c1_*` labels are the original values of `response_format.json_schema.name`. The tutorial selects a schema by rubric, and renaming the label would change the request sent to the model. The existing values allow exact request comparisons with earlier runs. This workflow evaluates the first pass only.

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

# Step 4: judge each pair. First edit judge_config/fuzzy_pair_judge.yaml --
# set models[0].model to a local model path or HF repo id, and size
# num_replicas/tensor_parallel_size to your GPUs.
python tutorials/eval/dedup/4_run_llm_judge.py \
  --input-path output/dedup_eval/keeper_removed_pairs_raw \
  --output-path output/dedup_eval/judged_pairs

# Step 5: summarize the results, and write disagreeing pairs out for
# manual review.
python tutorials/eval/dedup/5_analyze_results.py \
  --judge-output-path output/dedup_eval/judged_pairs \
  --disagreements-output output/dedup_eval/disagreements.jsonl
```

## Files

- `1_data_prep.py` -- downloads and extracts a Common Crawl sample with jusText.
- `2_run_fuzzy_dedup.py` -- runs `FuzzyDeduplicationWorkflow(perform_removal=False)`.
- `3_build_pair_dataset.py` -- builds labeled document pairs from fuzzy dedup's groups and removal decisions, using the per-strategy code in `build_pairs/`.
- `judge_config/fuzzy_pair_judge.yaml`, `judge_config/system.jinja`, `judge_config/pair.jinja` -- the Step 4 model settings, routed system instructions and document template. The four model output schemas are stored in `judge_config/response_formats.json`.
- `4_run_llm_judge.py` -- runs the Curator reader, display-order preparation, Data Designer inference, evidence validation and writer. Pass `--endpoint` with a base URL ending in `/v1` to reuse a running model.
  - [prepare_evidence.py](content_retention/prepare_evidence.py) selects the rubric in `profile_for` and builds the two requests with passage IDs for each display order.
  - [routed.py](content_retention/routed.py) connects preparation and validation to the pipeline and passes each prepared request to the Data Designer model.
  - [evidence.py](content_retention/evidence.py) checks the rubric-specific reply against the cited passages, maps its decision back to the original sides and converts valid evidence to the common JSON format. [retention.py](retention.py) then reconciles the two directional judgments.
- `5_analyze_results.py` -- buckets the judge's verdicts and reports disagreement rates against fuzzy dedup's decisions.

For a distributed Ray job, make the tutorial importable on each worker. For example, from the repository root:

```bash
ray job submit --address "$RAY_API_SERVER_ADDRESS" --working-dir tutorials/eval/dedup -- \
  python 4_run_llm_judge.py --input-path /shared/pairs --output-path /shared/judgments
```
