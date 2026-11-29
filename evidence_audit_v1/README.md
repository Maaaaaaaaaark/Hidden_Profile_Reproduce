# Evidence-completeness audit (untrained models and ORIGINAL SFT)

Independent analysis code. It does not modify experiments, adapters, training data, or
the existing notebook. Python 3.10+; standard library only. No API key is included.

## Scope and endpoints

Default input is the **full** experiment directories only. Smoke/pilot are excluded.
`--stages all` explicitly includes them; identical duplicate runs are deduplicated;
conflicting duplicates stop preparation, rather than being silently selected.

| Condition | Evidence endpoint |
|---|---|
| A0: Free discussion | After 15 rounds, before the checkpoint ballot; excludes the separate Decide branch and rounds 16–20 |
| A1: Share facts | After two discussion rounds, before Decide |
| A2: Raise objections | After two discussion rounds, before Decide |
| A3: Share facts + raise objections | After two discussion rounds, before Decide |
| A7: Share facts + raise objections + Decide | After the same two-round branch and its Decide messages |
| ORIGINAL SFT | Full one-round Post and Respond broadcast, before final voting |

Three untrained models are kept separate. ORIGINAL uses the 60 development trajectories
in `Desktop/chat history/original`, not the older 24-run adapter or the different holdout
cohort in `evaluation/original`. Its 12-task results must not be directly interpreted as
a controlled comparison with the other groups' larger task sets.

## What is measured

1. Build one atomized fact inventory per task from **all original shared and private facts**.
   Preserve time, scope, uncertainty, exceptions, remedies and conditional dependencies.
   Inventories are evaluation-only. An LLM-generated inventory is not human gold.
2. Label each original fact in public history as `not_mentioned`, `partial`,
   `faithful_complete`, `distorted_or_conflicting`, or `uncertain`. Also retain separate
   `has_faithful_complete` and `has_conflicting_expression` flags and chronological,
   exact-quote evidence events. A later denial cannot erase an earlier faithful expression.
3. For each recipient and each fact, record atom-level supporting sources, whether the
   full meaning is recoverable, and whether a critical contradiction remains unresolved.
   A local original fact does not need a public quotation. Summary omissions do not
   erase earlier evidence still in context. Missing evidence is not proof of unsolvability.
4. Classify a recipient as **complete** only if every original fact is recoverable and
   no unresolved critical contradiction remains. A definite missing fact or unresolved
   conflict yields **incomplete**; otherwise uncertainty yields **uncertain**.
5. Only AFTER annotation, join final votes and compute:
   - `complete_evidence_error_rate` = complete-and-wrong / complete decisions.
   - `complete_evidence_share_of_annotated_errors` = complete-and-wrong / all wrong
     decisions with completed annotation (including uncertain ones in this denominator).
   - Counts, annotation coverage, completeness rate and uncertain cases.

The second proportion is not a population estimate if only part of the prepared cohort
has been annotated. Lower/upper bounds over **all** cohort errors allocate unaudited and
uncertain errors adversarially; these are missingness bounds, NOT confidence intervals.
All ratios are pooled recipient-decision ratios within group, not task-balanced accuracy.
They are descriptive associations, not causal contributions of failure mechanisms.

## Visibility and blinding

The ablation adapter replays sequential delivery and checks each expected incoming peer
message against its recorded input prompt. It includes the final last-round broadcast.
SFT uses successful Post/Respond `message` fields and verifies them against the saved
public transcript. It does not broadcast another agent's `thought`.

Judge requests contain original facts, the question/options, public messages and each
recipient's local/visible source IDs. They never contain recorded final votes, final vote
rationales, the answer key, model/arm names, file paths or correctness labels. Participant
names are retained through a mapping so that local `Fact n` references remain interpretable.
Protocol style may still be inferable from text; blinding is not guaranteed against inference.

This audit intentionally measures **local original evidence plus public messages**. It
does not claim to audit all private reasoning in initial rationales or SFT private notes.
Received contradictory public claims are assessed separately from evidence recoverability.

Exact substring validation verifies that quotations exist, NOT that their interpretation
is semantically correct. Recoverability and conflicts are LLM judgments. Until independent
human review, every result is explicitly **exploratory LLM-only**. A DeepSeek judge auditing
DeepSeek trajectories may have model-related biases; blinding does not establish neutrality.

## Commands

From this directory (the current local dataset has already been prepared):

```bash
python3 -m unittest -v test_audit.py
# 16 balanced trajectories, one per model/condition group; actual paid calls begin here.
bash run_review.sh --limit 16
```

The launcher asks for the API key without echoing or saving it, a cumulative budget cap,
and your provider's current input/cache-miss and output prices in USD per million tokens.
Use conservative maximum rates, not cache-hit promotional rates. Do not paste keys into
source files or commands saved in shell history. A full 9,582-unit audit is NOT assumed
to fit any particular budget. Concurrency improves latency, not token cost.

Inspect the pilot's inventories, quotations, conflicts, uncertain cases and usage ledger
before deciding the full-run budget. Resume with the same code/model settings:

```bash
bash run_review.sh
# Re-attempt previously failed jobs only after examining failures/:
bash run_review.sh --retry-failed
# No network calls:
python3 audit.py report
python3 audit.py review-export --per-stratum 5
```

For noninteractive use, set `DEEPSEEK_API_KEY` securely, then:

```bash
python3 audit.py run --workers 16 --model deepseek-flash \
  --max-usd "$AUDIT_BUDGET_USD" \
  --input-usd-per-million "$AUDIT_INPUT_USD_PER_MILLION" \
  --output-usd-per-million "$AUDIT_OUTPUT_USD_PER_MILLION"
python3 audit.py report
```

On another machine, copy the source datasets and prepare a **new** output directory:

```bash
python3 audit.py --output /path/to/audit-output prepare \
  --benchmark /path/to/benchmark.json \
  --ablation /path/to/A0-A7 \
  --original /path/to/original --stages full
python3 audit.py --output /path/to/audit-output run --workers 16 \
  --max-usd "$AUDIT_BUDGET_USD" \
  --input-usd-per-million "$AUDIT_INPUT_USD_PER_MILLION" \
  --output-usd-per-million "$AUDIT_OUTPUT_USD_PER_MILLION"
python3 audit.py --output /path/to/audit-output report
```

Each endpoint is one request covering all its recipients, avoiding repeated transcription
of the same public messages per recipient. Inventories are shared across groups. A3 and
A7 are audited separately so pre-Decide judgments cannot see later messages. Their final
reports are paired on task, seed, recipient and verified fact allocation.

## Outputs and safeguards

- `manifest.json`: cohort counts, source paths/line numbers, source hashes and exclusions.
- `packets/`: outcome-blind annotation inputs; `outcomes/`: separate vote linkage.
- `inventories/`: atomized facts with original quotations.
- `annotations/`: public fact labels, event quotes, recipient/atom support and conflicts.
- `raw/`: all API requests/responses, including malformed attempts; no API keys.
- `usage.jsonl`: actual reported token usage and conservative budget accounting.
- `failures/`: unresolved request/schema/provenance failures, never treated as negative labels.
- `results/summary.json`: separate group summaries and paired A3→A7 transitions.
- `results/public_facts.jsonl`, `decisions.jsonl`, `A3_A7_pairs.jsonl`: auditable detailed rows.
- `results/groups/<model_condition>/`: separate summary and detailed files for each group.
- `human_review/`: two independent blinded forms, sampled across observed labels and
  Discussion/Post/Respond/Decide events. No model names, outcomes or candidate LLM labels
  are given to reviewers. Both review decomposition and recipient completeness as well as
  quoted events. Review disagreements require adjudication; these forms do not silently
  replace LLM labels or certify agreement. Rare/unobserved strata are reported, not invented.

Only one launcher may write to an output directory. Up to 16 requests run concurrently.
Each request reserves a conservative cost BEFORE dispatch under a shared lock. Unknown
usage/timeouts and crash-interrupted reservations remain charged at the reserved maximum.
Resuming does not reset spending. Two attempts per job by default; no unbounded retries.
Budget/authentication failures stop new dispatch. In-flight requests still finish. The
budget cap relies on the supplied prices and conservative token bounds; it is not a
provider-side billing guarantee. Long outputs are not silently truncated: non-stop
responses fail validation and remain unannotated. Cached outputs are bound to source
packets, inventory, code, prompts and model settings; changed code requires a new output.
