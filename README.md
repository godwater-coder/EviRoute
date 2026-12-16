# EviRoute

**An Evidence-Accessibility Routing Framework for Industrial Knowledge Question Answering**

EviRoute selects direct search, rule-based reasoning, relationship traversal or semantic retrieval based on which evidence can support the question. A structured representation carries the requested entity, attribute, constraints, relationship, scope and output through the pipeline. Verification determines whether to answer, request clarification or abstain.

## Check the reported metrics

From the repository root, run with Python 3.10+ on Linux, Windows or macOS. No external packages, API keys, models or GPU are needed for this check.

    python -B evaluation/verify.py

Expected final line:

    PASS: 5400 scored records, 30 main runs, 24 ablation runs, 24 paired intervals

The check aggregates per-question scores. It verifies question coverage, main results, round means and standard deviations, paired intervals, ablation metrics and response-state classification. Latencies come from the archived runs. This command does not rerun model inference or independently judge the answers.

## Main evaluation

Each domain has 100 fixed question IDs and three rounds per method. The two domains cover 26 lithium iron phosphate battery records and 129 floating offshore wind records.

| System | Battery accuracy | Wind accuracy | Battery evidence recall | Wind evidence recall |
|---|---:|---:|---:|---:|
| EviRoute | 86% | 77% | 83.93% | 76.02% |
| LightRAG | 36% | 32% | 52.59% | 48.37% |
| HippoRAG 2 | 27% | 20% | 58.93% | 54.87% |
| T-RAG | 29% | 33% | 45.51% | 46.13% |
| KG-RAG FMEA (historical) | 35% | 27% | 74.76% | 64.92% |

[Main results](results/main_comparison.csv) · [Runs](results/per_round.csv) · [Question types](results/per_type.csv) · [Paired intervals](results/paired_confidence_intervals.csv)

The uniform protocol uses Qwen2.5 7B, BGE-M3, temperature 0 and a final budget of five atomic evidence units. The selection manifest retains complete runs for EviRoute (v2), LightRAG (v4), HippoRAG 2 and T-RAG (v5). KG-RAG FMEA uses the project's schema adaptation and 600 earlier observations under a different protocol. Interpret those differences descriptively. The historical records include 180 clarification or abstention responses with empty answer text.

## Component analysis

[Within-batch ablations](results/ablation.csv) · [Per-question scores](results/ablation_per_question.csv)

| Configuration | Battery accuracy | Wind accuracy |
|---|---:|---:|
| Full in the ablation experiment | 98% | 92% |
| Without shared representation (A_IR) | 57% | 29% |
| Unified KG-RAG retrieval (A_UNIFIED_KGRAG) | 60% | 41.67% |
| Without final verification (A_V) | 87% | 79% |

These runs use a distinct evidence protocol. In 330 of 600 full-system ablation responses, more than five evidence entries were returned. Use the matched Full rows above for component effects. Comparing variants directly with 86% and 77% changes both the evidence budget and the component. The matched Full runs are counted once across the three comparisons.

## Data and scoring

- [Battery questions](data/battery/questions.jsonl) and [wind questions](data/wind/questions.jsonl) contain no gold answers. Use the question ID as the key. Ten prompt groups repeat. Wind IDs 068–070 and 071–073 have different reference answers within each group. [Quality flags](data/quality_flags.csv) document these cases. Scores retain every original ID.
- Accuracy requires the correct response state and matching structured claims for answered items. Recall uses the best coverage among alternative reference sets. Misanswer rate uses only the 25 control questions per domain.
- The original fidelity scorer gives full credit for empty claims and accepts declared derivations unless the surface check fails. See the [stricter supplement](results/strict_support_supplement.csv). T-RAG achieves higher fidelity than EviRoute.
- Paired bootstrap intervals resample question IDs after averaging three rounds, with 2,000 draws and seed 20261127.
- Source records: [Floating offshore wind](https://doi.org/10.5281/zenodo.21347446) and [battery case table](https://wenku.baidu.com/view/19f2065632b765ce0508763231126edb6e1a7643.html). Source tables, text-derived answers, raw prompts, model weights and infrastructure are excluded from this public distribution.

## Code and reproducibility

[Runtime](implementation/runtime) · [Adapters](implementation/adapters) · [Model settings](implementation/models.json) · [Upstream revisions](provenance.json) · [Ablation hashes](ablation_sources.json)

The implementation is an inspection snapshot with local paths adapted. Fresh runs require the original source snapshots, translations, tokenizer, Neo4j instance, Ollama services, pinned third-party checkouts, indexes and runtime manifests. Historical KG-RAG is represented by its recorded scores. Use the verification command above for the supported public workflow.

For an authorized full local archive, evaluation/replay.py expects predictions and gold annotations. The input reconstruction utility expects the two snapshot files under implementation/compat_v2/snapshots/materialized_v2 and implementation/manifests/value_aliases_en.json. The archived digests refer to original files before path adjustments. The upstream license is preserved in LICENSE. Third-party data and dependencies retain their own terms.
