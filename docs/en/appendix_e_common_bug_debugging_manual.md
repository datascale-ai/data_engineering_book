# Appendix E: Data-Engineering Failure Diagnosis and Troubleshooting Manual

## E.1 Scope

This appendix addresses recurring engineering failures in data acquisition, parsing, cleaning, annotation, evaluation, agent systems, and data platforms. It provides investigation sequences and evidence templates rather than tool-specific command collections. Parameters and interfaces should be verified against the project version and current official documentation.

It organizes recurring issues from platform operations in Part VIII, agent workflows in Part X, specialized datasets in Part XII, and project cases in Part XIV into symptom indexes and investigation paths.

Troubleshooting should do more than restore the current job. It must determine the impact scope, preserve evidence, verify the correction, and reduce recurrence through regression samples and process controls.

For book-specific context, see [Chapter 25](part8/ch25_data_versioning_experiment_tracking.md) for data-version and experiment-tracking issues, [Chapter 26](part8/ch26_data_platform_observability.md) for platform alerts and attribution, [Part X](part10/index.md) for agent execution and permissions, [Part XII](part12/index.md) for parsing, quality, and evaluation cases, and [Part XIV](part14/index.md) for end-to-end project failures and acceptance.

For specific failure families, compare agent permissions, invocation, and state with [Chapters 32–35](part10/index.md) and [Project 15](part14/p15_dataagent_semantic_nl2sql_agent.md); document-table parsing and structural validation with [Chapter 40](part12/ch40_visual_document_table_data_engineering.md); visual evidence and tool trajectories with [Chapter 41](part12/ch41_visual_reasoning_tool_data_engineering.md); reasoning-trace compression and supervision masks with [Chapter 43](part12/ch43_reasoning_trace_compression_data_engineering.md) and [Project 12](part14/p12_r1_reasoning_flywheel.md); and recipe or generative-media pipelines with [Part XIII](part13/index.md) and [Projects 13–14](part14/index.md).

## E.2 Troubleshooting Principles

1. **Freeze the evidence before changing the system.** Preserve data versions, configurations, logs, failed samples, environment details, and the time window.
2. **Inspect data boundaries before model behavior.** Input changes, split leakage, and cache mismatches often appear as model defects.
3. **Test one hypothesis at a time.** Simultaneous changes destroy causal attribution.
4. **Compare intermediate artifacts.** Inspect counts, schemas, distributions, and samples at each layer, not only the final metric.
5. **Every correction requires a regression test.** “Not reproduced again” is not evidence that the defect is resolved.
6. **Contain security and compliance incidents first.** Sensitive-data exposure or unauthorized access requires isolation, freezing, and escalation before ordinary debugging.

## E.3 Symptom Index

Table E-1 maps observable symptoms to the first inspection layer and evidence to preserve.

*Table E-1: Common symptoms and the first layer to inspect. Source: compiled by the authors.*

| Symptom | First layer to inspect | Initial evidence |
| :-- | :-- | :-- |
| Sudden drop in raw sample count | Acquisition and access | Source response codes, time window, credentials, incremental cursor |
| Missing or disordered document content | Parsing | File type, parser version, page-layout samples, OCR logs |
| Sharp reduction after deduplication | Cleaning and deduplication | Threshold, tokenization, hash configuration, duplicate clusters |
| Sudden training degradation | Data version and training input | Manifest, distribution differences, tokenizer, sample packing |
| Sudden evaluation improvement | Split and contamination | Splits, near-duplicate matches, cache, benchmark version |
| Evaluation conflicts with human judgment | Metrics and slices | Scoring rules, difficult samples, group slices, review records |
| Lower annotation agreement | Guidelines and personnel | Guideline version, disputed samples, annotator distribution, review records |
| Agent invokes the wrong tool | Permissions and routing | Tool schema, selection trajectory, context, policy version |
| Rollback does not remove the defect | Cache and downstream artifacts | Cache key, index version, service configuration, data dependencies |
| Only some nodes fail | Environment and distributed state | Image, dependencies, shards, node logs, retries |
| Sensitive information appears in output | Governance and output control | Source sample, masking record, retrieved evidence, access logs |

The index identifies the first investigation direction only. A parsing defect, for example, may alter cleaning statistics and then affect training and evaluation. After the initial check, trace the impact both upstream and downstream through the lineage.

## E.4 Acquisition and Parsing Failures

Table E-2 summarizes causes, inspection methods, and verification for acquisition and parsing failures.

*Table E-2: Acquisition and parsing troubleshooting matrix. Source: compiled by the authors.*

| Symptom | Likely causes | Investigation | Correction and verification |
| :-- | :-- | :-- | :-- |
| Collection volume drops | Rate limiting, expired authentication, page redesign | Compare response codes, collection rate, and failed URLs | Adjust throttling or parsing; replay a fixed URL set |
| Incremental records repeat | Cursor or watermark was not persisted | Inspect batch boundaries and primary keys | Repair checkpointing; rerun adjacent batches and measure overlap |
| Main text is missing | Content extraction rule is too strict | Compare raw HTML with extracted content | Add fallback parser; sample multiple page templates |
| PDF fields shift | Layout, font, or OCR path differs | Preserve page image, text boxes, and reading order | Route by document type; test tables and multicolumn pages |
| Audio or video timeline drifts | Sample rate, frame rate, or slicing unit differs | Align source metadata and slice indices | Standardize the time base; replay boundary segments |

The raw layer must remain available. If source files are overwritten, the team cannot distinguish source changes, transfer corruption, and parser defects. Parser corrections should be verified against a fixed regression set containing ordinary, extreme-layout, damaged, and empty files.

## E.5 Cleaning, Deduplication, and Split Failures

Table E-3 distinguishes filtering, deduplication, contamination, split, and training-input failures.

*Table E-3: Cleaning, deduplication, and split troubleshooting matrix. Source: compiled by the authors.*

| Symptom | Likely causes | Investigation | Correction and verification |
| :-- | :-- | :-- | :-- |
| Filter rate rises abnormally | Threshold changed, field became empty, language detector drifted | Count removals by rule and inspect boundary samples | Roll back or stratify thresholds; compare distributions |
| Deduplication removes valid data | Granularity too small, threshold too low, templates dominate | Inspect duplicate clusters and representative selection | Separate templates from content; verify long-tail recall |
| Contamination is missed | Inconsistent normalization or exact matching only | Run near-duplicate and semantic matching against the test set | Normalize consistently; add contamination regression cases |
| Split leakage appears | Related samples were randomly separated | Group by entity, document, or time | Rebuild group-aware splits; freeze the split manifest |
| Training-input length changes | Tokenizer or truncation policy changed | Compare token lengths and discard rates | Lock the tokenizer; rebuild packed data and run smoke training |

Preserve both removed and retained samples during diagnosis. Retained samples alone cannot reveal over-cleaning, while aggregate counts cannot show systematic loss of a language, source, or domain.

## E.6 Annotation, Synthesis, and Evaluation Failures

Table E-4 summarizes the principal failure modes in annotation, synthesis, and evaluation.

*Table E-4: Annotation, synthesis, and evaluation troubleshooting matrix. Source: compiled by the authors.*

| Symptom | Likely causes | Investigation | Correction and verification |
| :-- | :-- | :-- | :-- |
| Annotation agreement declines | Guidelines changed, task is too difficult, workforce shifted | Calculate agreement by annotator and class; review disputes | Revise and calibrate rules; relabel a fixed gold set |
| Synthetic samples become formulaic | Prompt template is narrow or generator collapses | Compare n-grams, semantic clusters, and structures | Diversify conditions and generators; add diversity gates |
| Automated validation passes but humans find errors | Validator covers too few conditions | Enumerate exactly what the validator checks | Add layered validation and human sampling; retain counterexamples |
| Evaluation score fluctuates | Randomness, service version, or samples changed | Lock seed, model, prompt, and evaluation set | Freeze an evaluation snapshot; repeat and report intervals |
| Average is stable but critical slice regresses | Aggregate metric hides the slice | Inspect language, domain, difficulty, and risk slices | Add slice gates and failed-sample regression tests |

When a model judge is used, record its model, version, prompt, sampling parameters, and retry policy. A single model-judge output is not error-free ground truth; high-risk conclusions require human review or an independent evaluation method.

## E.7 Agent and Data-Platform Failures

Table E-5 helps locate tool-invocation, state, write-back, queue, and rollback failures.

*Table E-5: Agent and data-platform troubleshooting matrix. Source: compiled by the authors.*

| Symptom | Likely causes | Investigation | Correction and verification |
| :-- | :-- | :-- | :-- |
| Wrong tool is invoked | Tool descriptions overlap or constraints are weak | Replay the selection trajectory and inspect tool schemas | Tighten descriptions and permissions; run a fixed trajectory set |
| Parameters are valid but semantically wrong | Context fields map to the wrong object | Compare plan, parameters, and actual target | Add type and business constraints; test boundary requests |
| State is lost or action repeats | Missing idempotency key, checkpoint, or retry design | Inspect event IDs and execution records | Add idempotency; test interruption recovery |
| Write-back overwrites a correct result | Missing version check or concurrency control | Inspect write version and conflict records | Use optimistic locking or approval; test concurrent writes |
| Platform job waits indefinitely | Upstream block, resource starvation, or unhandled dead letter | Inspect queues, resources, and timeout | Add timeout, isolation queue, and dead-letter alert |
| Rollback is ineffective | Cache, index, or downstream service did not change | Compare version identifiers across layers | Clear or version caches jointly; replay end to end |

Agent diagnosis cannot rely only on the final answer. Preserve input, state, plan, tool choice, arguments, tool result, exception, permission decision, and final output so that model-decision, tool-implementation, and data-state failures can be separated.

## E.8 Version, Cache, Permission, and Environment

Environment defects often reproduce on one machine but not another. Compare operating system, runtime, lockfiles, drivers, hardware, locale, and environment variables. A container tag should resolve to an immutable digest rather than relying only on `latest`.

A cache must define its key, value, lifetime, and associated data version. If data or indexes change while cache keys omit version identifiers, stale results will contaminate the new pipeline. Permission diagnosis should distinguish insufficient permission, expired credential, absent resource, and unreachable network instead of treating all cases as retryable.

Do not temporarily broaden permissions over sensitive data merely to test a hypothesis. Use masked samples, controlled accounts, and audited access, then verify that temporary credentials and grants have been revoked.

## E.9 Debugging Record and Postmortem Template

Table E-6 provides the minimum fields from symptom and evidence through root cause and regression testing.

*Table E-6: Minimum debugging record. Source: compiled by the authors.*

| Field | Content |
| :-- | :-- |
| `incident_id` | Unique identifier |
| `detected_at` | First detection time and time zone |
| `symptom` | Observable anomaly without an unverified cause |
| `affected_scope` | Affected data versions, jobs, services, and users |
| `evidence_snapshot` | Location of logs, configurations, samples, environment, and monitoring snapshots |
| `hypotheses` | Candidate causes and verification status |
| `root_cause` | Cause supported by evidence |
| `mitigation` | Containment and temporary recovery |
| `permanent_fix` | Long-term correction and owner |
| `regression_test` | New or revised regression check |
| `follow_up` | Due date, owner, and review result |

A postmortem should distinguish trigger, direct cause, systemic cause, and factors that amplified the impact. Its purpose is to explain why gates, monitoring, or review did not detect the defect earlier, not to focus blame on a single action.

## E.10 Regression-Verification Checklist

Before closing a failure, verify that:

1. The original failed sample has become a fixed regression case.
2. Ordinary and adjacent boundary samples did not regress.
3. Counts, schema, distribution, and versions match expectations.
4. Downstream caches, indexes, training inputs, and evaluation artifacts were updated.
5. Permissions, sensitive-data controls, and external-call boundaries were not left relaxed.
6. Monitoring can alert on recurrence of the same failure.
7. Correction, rollback, and deletion paths were exercised outside production.
8. Documentation, ownership, and change records were updated.

A failure should be closed only after the correction evidence, regression results, and impact scope have been confirmed. Unexplained differences remain known risks with review dates; “currently normal” is not a closure criterion.

## References

Amershi S, Begel A, Bird C, DeLine R, Gall H, Kamar E, Nagappan N, Nushi B, Zimmermann T (2019) Software Engineering for Machine Learning: A Case Study. In: Proceedings of the 41st International Conference on Software Engineering: Software Engineering in Practice, pp 291–300. https://doi.org/10.1109/ICSE-SEIP.2019.00042.

Breck E, Polyzotis N, Roy S, Whang S, Zinkevich M (2019) Data Validation for Machine Learning. Proceedings of Machine Learning and Systems 1:334–347.

Sculley D, Holt G, Golovin D, Davydov E, Phillips T, Ebner D, Chaudhary V, Young M, Crespo J-F, Dennison D (2015) Hidden Technical Debt in Machine Learning Systems. In: Advances in Neural Information Processing Systems 28.
