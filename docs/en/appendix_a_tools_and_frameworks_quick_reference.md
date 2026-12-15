# Appendix A: Tools and Frameworks Quick Reference

## A.1 How to Use This Appendix

This appendix supports tool selection and architecture review; it is not an exhaustive product catalog. Define the lifecycle stage, deliverable, data scale, deployment boundary, and governance requirements before comparing tools. Named products illustrate capability categories rather than purchasing recommendations. Recheck versions, licenses, maintenance status, and deployment conditions when a project begins or freezes a release.

This appendix is a tool reference for the book's engineering methods. Part VIII covers data operations and platforms; Part IX, assets and contracts; Part X, data-engineering agents; Parts XII and XIII, datasets and model recipes; and Part XIV, project cases. During design or reproduction, use the lifecycle matrix to locate tool categories, then use the selection checklist to verify versions, licenses, data boundaries, and exit plans.

For rapidly evolving open-source projects, record both the verification date and supporting evidence. Table A-1 lists the minimum fields.

*Table A-1: Tool-information verification fields. Source: compiled by the authors.*

| Field | Required record |
| :-- | :-- |
| tool_name | Official tool or framework name |
| capability_scope | Problems addressed and explicitly excluded |
| verified_at | Date on which documentation, version, and license were checked |
| version_or_commit | Release or commit used in the assessment |
| license | Software license and additional restrictions |
| deployment_mode | Local, self-hosted, managed service, or hybrid |
| data_boundary | Whether data leave the controlled environment or reach external services |
| integration_points | Interfaces to storage, orchestration, identity, and observability systems |
| exit_plan | Export method, alternative, and migration cost |

## A.2 Lifecycle Tool Matrix

Table A-2 organizes tool categories by deliverable. Selection should prioritize whether artifacts can be versioned, reviewed, and transferred rather than comparing feature counts in isolation.

*Table A-2: Data-engineering lifecycle and tool categories. Source: compiled by the authors.*

| Stage | Core deliverables | Tool category | Representative tools or technologies | Main verification points |
| :-- | :-- | :-- | :-- | :-- |
| Ingestion | Raw data, provenance records, acquisition logs | Crawlers, connectors, document parsers | Scrapy, Airbyte, Apache Tika, Unstructured | Authorization, incremental strategy, retry behavior |
| Storage and versioning | Layered data, snapshots, manifests | Object storage, table formats, data versioning | S3-compatible storage, Apache Iceberg, Delta Lake, DVC, lakeFS | Immutable raw layer, snapshot, rollback |
| Cleaning and transformation | Rules, exception samples, transformed artifacts | Batch/stream processing and validation | Spark, Ray Data, Apache Beam, Great Expectations | Idempotency, exception isolation, resource limits |
| Annotation and review | Tasks, adjudication records, quality reports | Annotation and review platforms | Label Studio, Doccano, CVAT | Guideline version, blind review, adjudication, export |
| Training preparation | Frozen splits, training packages, indexes | Columnar formats, dataset libraries, packagers | Parquet, Arrow, JSONL, Hugging Face Datasets | Deduplication, decontamination, split freeze, schema |
| Experiment and evaluation | Runs, metrics, slices, evidence | Experiment tracking, evaluation, visualization | MLflow, Weights & Biases, task-specific evaluators | Data-version binding, reruns, error export |
| Release and operation | Release packages, data cards, change records | Artifact repositories, release platforms, observability | Object storage, code hosting, dataset hubs | License, sign-off, monitoring, withdrawal |

## A.3 Ingestion, Storage, and Version Governance

The ingestion layer should preserve both provenance records and engineering-processing records. The former explain where and when data were obtained and under what authorization; the latter explain conversion, filtering, masking, and sampling before downstream use.

Use at least the four layers in Table A-3. Object storage holds files but does not automatically provide version semantics; long-lived assets require snapshots, commits, or data-versioning systems.

*Table A-3: Data layers and controls. Source: compiled by the authors.*

| Layer | Main content | Control requirements |
| :-- | :-- | :-- |
| Raw | Source files and provenance metadata | Preserve original form, restrict writes, record checksums |
| Staging | Parsed, transformed, and cleaned intermediates | Record rule versions and support reconstruction |
| Curated | Formal training and evaluation data | Freeze schema, splits, and quality report |
| Release | Internal or public artifacts | Bind license, data card, sign-off record, and withdrawal path |

`Git` is suitable for code, configuration, schemas, and documentation. `DVC`, `lakeFS`, and lakehouse table formats are better suited to large-file references, snapshots, and large tabular datasets. A common pattern uses `Git` as the control plane and object storage plus data versioning as the data plane. Commands, remote configuration, and compatibility must be verified against current official documentation (DVC Contributors 2026).

## A.4 Cleaning, Validation, and Training Preparation

Choose processing frameworks by data form, computational pattern, and recovery requirements. Text-line batch processing commonly fits Spark, Ray Data, or Beam; document and table tasks combine parsers, schema validators, and columnar storage; audio and video require transcoding and media-integrity checks; agent trajectories require structured events and replay.

*Table A-4: Quality-validation layers. Source: compiled by the authors.*

| Layer | Key question | Common implementation |
| :-- | :-- | :-- |
| Structural | Can files be read, and are fields and types complete? | Schema validator, Pydantic, format checker |
| Statistical | Did distributions, missing rates, or outliers drift? | Profiling, statistical scripts, monitoring dashboards |
| Semantic | Is content coherent, relevant, and free of obvious risk? | Rules, model review, human sampling |
| Task | Does data satisfy the training or evaluation protocol? | Task validator, benchmark isolation, contamination scan |

Validation should produce failed samples, reason categories, and disposition suggestions rather than only pass/fail. Deduplication, decontamination, and splitting should also remain separate: identify exact and near duplicates, scan for leakage into controlled evaluations, and then create and freeze train, validation, and test splits with distinct reason codes.

## A.5 Annotation, Experiment Tracking, and Evaluation

Evaluate annotation platforms by task definition, review, adjudication, disputed-sample recovery, and export. Preserve the guideline version, batch, annotator or role, review result, adjudication record, and export checksum.

Experiment tracking must bind model parameters to data versions. Table A-5 gives a minimum record.

*Table A-5: Minimum experiment and evaluation tracking fields. Source: compiled by the authors.*

| Field | Meaning |
| :-- | :-- |
| dataset_version | Training or evaluation data version |
| split_version | Split procedure and version |
| code_version | Training, inference, and evaluation code version |
| prompt_or_template_version | Prompt, template, or generation-protocol version |
| environment | Dependencies, hardware, and runtime parameters |
| metrics_and_slices | Aggregate metrics, slice metrics, and uncertainty information |
| evidence_uri | Predictions, failure samples, and logs |
| decision | Release, rollback, or write-back decision |

Evaluation tools should support reruns, slice comparison, failed-sample export, and evidence retention. A system that records only a final average cannot support attribution, review, or release decisions.

## A.6 Multimodal, Retrieval-Augmented, and Agent Scenarios

A document or multimodal toolchain should separate parsing, storage, retrieval, and decision layers. Parsing outputs text, layout regions, and structure; storage preserves file references, pages, bounding boxes, and provenance; retrieval produces candidate evidence; the decision layer answers, abstains, and cites evidence. This separation distinguishes parsing failures from retrieval and reasoning failures.

An agent-data toolchain should treat tool choice, arguments, observations, recovery, and stopping conditions as formal assets. Verify whether it:

- preserves the complete event sequence and required environment state;
- replays critical steps and supports deterministic checks;
- binds final outputs to intermediate evidence;
- extracts failed trajectories into regression sets; and
- classifies and masks credentials, personal information, and tool returns.

## A.7 Three Minimum Tool Combinations

*Table A-6: Three minimum capability combinations. Source: compiled by the authors.*

| Scenario | Suggested combination | Suitable boundary |
| :-- | :-- | :-- |
| Small research and public reproduction | Git + data versioning + object storage + Python batch processing + lightweight annotation + experiment tracking | Moderate scale with emphasis on handoff and fixed releases |
| Enterprise data platform | Workflow orchestration + distributed processing + lakehouse format + validation + identity and access + unified observability | Multiple teams, continuing ingestion, stronger audit requirements |
| Multimodal and agent systems | Object storage + structured metadata + multimodal parsing + trajectory storage and replay + task-specific evaluation | Documents, media, tool calls, and evidence chains coexist |

When using distribution ecosystems such as Hugging Face Datasets, verify dataset cards, access control, split configuration, and licensing (Hugging Face 2026). With tracking systems such as MLflow, confirm that runs, artifacts, and data-version fields can be exported together (MLflow Authors 2026).

## A.8 Selection Checklist

*Table A-7: Tool-selection checklist. Source: compiled by the authors.*

| Check | Question | Blocking signal |
| :-- | :-- | :-- |
| Capability boundary | What does the tool solve, and what does it not solve? | One platform is expected to replace process design |
| Data boundary | Do data leave the controlled domain, and does the provider retain inputs? | Data flow or deletion mechanism is unknown |
| Version and license | Which version is assessed, and does its license permit the use? | License is unclear or version is unsupported |
| Reproducibility | Can inputs, configuration, environment, and output be fixed? | Runs only in one person's environment |
| Observability | Can failed samples, logs, and metrics be exported? | Only final status is available |
| Access and audit | Are least privilege, traceability, and credential isolation supported? | Shared administrator account or plaintext credential |
| Interoperability | Can data be imported and exported in open formats? | Critical assets are locked in proprietary formats |
| Operating cost | Who owns upgrades, backup, capacity, and support? | No owner or resource budget |
| Exit plan | What is the alternative and migration path? | Data and metadata cannot be fully exported |

Record the candidates, assessed versions, verification date, scope, blockers, risk acceptor, and review date in a one-page selection decision. Rapidly changing or externally hosted tools should be reviewed again at release gates rather than relying indefinitely on a one-time assessment.

## References

Gebru T, Morgenstern J, Vecchione B, Vaughan J W, Wallach H, Daumé H III, Crawford K (2021) Datasheets for Datasets. Communications of the ACM 64(12):86–92. https://doi.org/10.1145/3458723.

Mitchell M, Wu S, Zaldivar A, Barnes P, Vasserman L, Hutchinson B, Spitzer E, Raji I D, Gebru T (2019) Model Cards for Model Reporting. In: Proceedings of the Conference on Fairness, Accountability, and Transparency, pp 220–229. https://doi.org/10.1145/3287560.3287596.

Pushkarna M, Zaldivar A, Kjartansson O (2022) Data Cards: Purposeful and Transparent Dataset Documentation for Responsible AI. In: Proceedings of the 2022 ACM Conference on Fairness, Accountability, and Transparency, pp 1776–1826. https://doi.org/10.1145/3531146.3533231.

DVC Contributors (2026) DVC Documentation. https://dvc.org/doc.

Hugging Face (2026) Datasets Documentation. https://huggingface.co/docs/datasets/.

MLflow Authors (2026) MLflow Documentation. https://mlflow.org/docs/latest/.
