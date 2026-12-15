# Appendix C: Cost Estimation and Resource Templates

## C.1 How to Use This Appendix

This appendix estimates the full lifecycle cost of a data-engineering project, from ingestion and processing through release and maintenance. Every monetary estimate should state its currency, tax treatment, and price-verification date. Every resource estimate should state its unit, measurement period, and environment. Numbers without these fields are not comparable across projects and should not be used for approval.

It is intended for platform operations in Part VIII, specialized datasets and benchmark maintenance in Part XII, and project planning in Part XIV. Readers can apply the templates to the deliverables and operating scale of a project case to make budget assumptions comparable.

Provide both a baseline and a stress scenario. The baseline reflects expected throughput and rework; the stress scenario reflects data growth, reruns, increased human review, or external-service price changes.

## C.2 Variables, Units, and Measurement Periods

*Table C-1: Common cost variables. Source: compiled by the authors.*

| Variable | Meaning | Recommended unit |
| :-- | :-- | :-- |
| \(N\) | Number of samples to process | Record, page, minute, or file |
| \(S\) | Data volume | GB or TB |
| \(r_p\) | Proportion passing automated processing | 0–1 |
| \(r_r\) | Proportion requiring human review | 0–1 |
| \(t_a\) | Processing or annotation time per sample | Minutes/sample |
| \(c_h\) | Unit labor cost | Currency/person-hour |
| \(g\) | Compute use | GPU-hour, NPU-hour, or CPU core-hour |
| \(c_g\) | Unit compute price | Currency/resource-hour |
| \(q\) | External-service volume | Request, token, page, or minute |
| \(c_q\) | External-service unit price | Currency/billing unit |
| \(m\) | Monthly storage | GB-month or TB-month |
| \(c_m\) | Unit storage price | Currency/GB-month or TB-month |
| \(r_f\) | Failure or rework rate | 0–1 |

Also record `measurement_window`, `price_verified_at`, `currency`, `tax_included`, `environment`, and `assumption_source`. Verification dates matter particularly for cloud compute, external model APIs, and contracted labor.

## C.3 Total-Cost Model

Lifecycle cost can be expressed as:

\[
C_{total}=C_{ingest}+C_{process}+C_{annotate}+C_{compute}+C_{evaluate}+C_{store}+C_{release}+C_{maintain}+C_{risk}
\]

\(C_{risk}\) is not an arbitrary contingency. It should be derived from observed failure rates, rework volume, and recovery cost. For failure probability \(p_f\) and average rerun cost \(C_f\):

\[
C_{risk}=p_f \times C_f
\]

When historical evidence is insufficient, report an assumption interval rather than an unjustified point estimate. Separate one-time construction cost from recurring maintenance so that an initial budget does not hide later evaluation, release, and incident-response costs.

## C.4 Lifecycle Estimation Template

Quantity and unit price must use compatible units. State formulas and evidence in the assumptions column.

*Table C-2: Lifecycle cost worksheet. Source: compiled by the authors.*

| Stage | Cost item | Quantity | Unit | Unit price | Subtotal | Period | Assumptions and evidence |
| :-- | :-- | --: | :-- | --: | --: | :-- | :-- |
| Ingestion | Provenance review, collector development, bandwidth |  |  |  |  |  |  |
| Parsing | OCR, layout analysis, media transcoding |  |  |  |  |  |  |
| Cleaning | Rule development, batch processing, exception review |  |  |  |  |  |  |
| Annotation | First pass, review, adjudication, guideline maintenance |  |  |  |  |  |  |
| Synthesis | Generation, filtering, sampling, regeneration |  |  |  |  |  |  |
| Training | Formal runs, tuning, failed reruns |  |  |  |  |  |  |
| Evaluation | Inference, human review, slice analysis |  |  |  |  |  |  |
| Storage | Raw, intermediate, curated, and archive layers |  |  |  |  |  |  |
| Release | Documentation, baselines, artifacts, sign-off |  |  |  |  |  |  |
| Operation | Monitoring, tickets, upgrades, incident response |  |  |  |  |  |  |

## C.5 Processing and Labor Cost

Ingestion includes provenance verification, connector or collector development, retries, and raw retention. Cleaning includes rule design, batch processing, exception review, and reruns after rule changes. Estimating from retained data alone systematically omits rejected samples and intermediate artifacts.

Annotation cost may be estimated as:

\[
C_{annotation}=N \times (t_{first}+r_{review}t_{review}+r_{dispute}t_{arbitration}) \times \frac{c_h}{60}+C_{guide}+C_{platform}
\]

Time is in minutes; \(r_{review}\) and \(r_{dispute}\) are review and adjudication rates. Preference ranking, document-region annotation, speech, and high-risk-content tasks normally require larger review and adjudication allocations.

Synthetic-data cost includes protocol design, model calls, automated filtering, human sampling, and regeneration. Lower generation price does not necessarily reduce end-to-end cost when acceptance rates are low. Table C-3 records quantities, review rates, and subtotals for annotation and synthetic data.

*Table C-3: Annotation and synthetic-data detail. Source: compiled by the authors.*

| Item | Unit | Quantity | Price or effort | Review rate | Subtotal | Notes |
| :-- | :-- | --: | --: | --: | --: | :-- |
| First-pass annotation | Record, page, or minute |  |  |  |  |  |
| Review | Record, page, or minute |  |  |  |  |  |
| Adjudication | Record, page, or minute |  |  |  |  |  |
| Generation | Token, request, or resource-hour |  |  |  |  |  |
| Automated filtering | Resource-hour or request |  |  |  |  |  |
| Human sampling | Record or person-hour |  |  |  |  |  |
| Regeneration | Record, request, or resource-hour |  |  |  |  |  |

## C.6 Compute, Storage, Network, and External Services

Training cannot be estimated from device count alone. Record device type and count, billed time, effective throughput, parallelism, checkpoint interval, and rerun probability. Model, data, and pipeline parallelism change throughput, memory demand, and recovery cost (Narayanan et al. 2021). Table C-4 provides a common set of compute-estimation fields.

*Table C-4: Compute estimation template. Source: compiled by the authors.*

| Workload | Device or service | Count | Billed time/volume | Unit price | Utilization assumption | Rerun reserve | Subtotal |
| :-- | :-- | --: | --: | --: | --: | --: | --: |
| Data preparation | CPU/accelerator |  |  |  |  |  |  |
| Tuning and trials | GPU/NPU |  |  |  |  |  |  |
| Formal training | GPU/NPU |  |  |  |  |  |  |
| Offline evaluation | GPU/NPU/API |  |  |  |  |  |  |
| Online inference | Instance/token |  |  |  |  |  |  |

Separate offline batch inference, online service, and evaluation. Context length, batch size, cache hit rate, peak concurrency, and output length materially affect cost. Memory-management techniques such as PagedAttention may improve effective throughput, but estimates should use project-specific load tests (Kwon et al. 2023).

Storage and network estimates should separate Raw, Staging, Curated, Release, and Archive layers and state retention, access frequency, replica count, and region. External model judging, OCR, translation, masking, and retrieval calls should remain separate from a generic “other” category. Table C-5 consolidates the required measurement fields.

*Table C-5: Storage, network, and external-service template. Source: compiled by the authors.*

| Category | Volume | Unit | Retention or call period | Unit price | Replica/region | Subtotal |
| :-- | --: | :-- | :-- | --: | :-- | --: |
| Raw storage |  | GB-month/TB-month |  |  |  |  |
| Intermediate artifacts |  | GB-month/TB-month |  |  |  |  |
| Curated and release versions |  | GB-month/TB-month |  |  |  |  |
| Archive and backup |  | GB-month/TB-month |  |  |  |  |
| Retrieval and cross-region traffic |  | GB/TB |  |  |  |  |
| External API |  | Request/token/page |  |  |  |  |

## C.7 Three Project Templates

Table C-6 compares budget priorities for small research and validation, medium team projects, and open benchmarks or cross-organization collaboration.

*Table C-6: Budget priorities by project type. Source: compiled by the authors.*

| Project type | Budget priority | Items not to omit |
| :-- | :-- | :-- |
| Small research and validation | Labor, limited compute, reproducible experiments | Data versions, reruns, result review, environment freeze |
| Medium team project | Multi-role collaboration and periodic delivery | Ingestion maintenance, exception review, access audit, continuing evaluation |
| Open benchmark or cross-organization collaboration | Public release and long-term maintenance | Permission, baseline reproduction, submission review, withdrawal, handoff |

Small research and validation projects should prioritize traceable assumptions, data, and environments instead of concentrating the budget in one formal run. Medium projects should separate development, runtime, and maintenance accounts. Open benchmarks and cross-organization projects additionally need documentation updates, submission review, dispute handling, version migration, and end-of-collaboration disposition.

## C.8 Budget Ledger and Variance Analysis

Use a continuous ledger instead of disconnected spreadsheets for each period.

*Table C-7: Minimum budget-ledger fields. Source: compiled by the authors.*

| Field | Meaning |
| :-- | :-- |
| budget_cycle | Project stage, quarter, or release cycle |
| asset_scope | Data, model, or system covered |
| cost_category | Lifecycle cost category |
| planned_quantity / actual_quantity | Planned and actual use |
| planned_cost / actual_cost | Planned and actual cost |
| variance | Amount and percentage difference |
| variance_reason | Price, scale, rework, incident, or scope change |
| one_off_or_recurring | Construction or recurring maintenance |
| reusable_output | Data versions, rules, tools, or documentation produced |
| owner | Person responsible for explanation and action |

Separate unit-price changes, workload changes, and rework. Overspending does not necessarily indicate failure, and underspending does not necessarily indicate efficiency. Omitting review, archival, or security controls merely defers cost.

## C.9 Scenario and Sensitivity Analysis

Before approval, calculate at least one stress scenario for data volume, human-review rate, effective throughput, rerun rate, external-service price, and retention. Variables with the largest cost effect should enter operational monitoring. Table C-8 records scenario changes and responses.

*Table C-8: Scenario-analysis template. Source: compiled by the authors.*

| Variable | Baseline | Stress value | Total-cost change | Trigger | Response |
| :-- | --: | --: | --: | :-- | :-- |
| Data volume |  |  |  |  |  |
| Human-review rate |  |  |  |  |  |
| Effective compute throughput |  |  |  |  |  |
| Failed-rerun rate |  |  |  |  |  |
| External-service price |  |  |  |  |  |
| Retention period |  |  |  |  |  |

Project reviews should examine lifecycle cost distribution, variance sources, and reusable assets together. This distinguishes growth, quality control, technical debt, and one-time construction and produces verifiable inputs for the next estimate.

## References

Narayanan D, Shoeybi M, Casper J, LeGresley P, Patwary M, Catanzaro B (2021) Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM. In: Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis. https://doi.org/10.1145/3458817.3476209.

Kwon W, Li Z, Zhuang S, Sheng Y, Zheng L, Yu C H, Gonzalez J E, Zhang H, Stoica I (2023) Efficient Memory Management for Large Language Model Serving with PagedAttention. In: Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles, pp 611–626. https://doi.org/10.1145/3600006.3613165.

Patterson D, Gonzalez J, Le Q, Liang C, Munguia L, Rothchild D, So D, Texier M, Dean J (2021) Carbon Emissions and Large Neural Network Training. arXiv:2104.10350. https://doi.org/10.48550/arXiv.2104.10350.
