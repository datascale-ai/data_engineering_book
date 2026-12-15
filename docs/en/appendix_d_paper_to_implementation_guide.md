# Appendix D: Reproducing Research and Delivering Engineering Artifacts

## D.1 Scope

This appendix describes how to convert a paper, technical report, or research prototype into an engineering artifact that can be reviewed, executed, and handed over. It builds on the specialized-dataset and evaluation-protocol analyses in Part XII and the open data recipes in Part XIII, and provides a common reproduction and handoff framework for Projects 11–15 in Part XIV. It distinguishes research reproduction, engineering experimentation, and production delivery, and identifies the evidence required for each.

Choose a book case by objective: [Project 11: Mini-DeepSeek Pre-Training Reproduction](part14/p11_mini_deepseek.md) focuses on minimum reproduction of an open recipe; [Project 12: A Pedagogical R1 Reasoning Data Flywheel](part14/p12_r1_reasoning_flywheel.md) on a reasoning-data loop; [Project 13: Qwen-VL Multimodal Instruction Factory](part14/p13_multimodal_instruction_factory.md) and [Project 14: Video Generation Data Pipeline](part14/p14_video_generation.md) on multimodal and generative data; and [Project 15: DataAgent Semantic Business Intelligence Assistant](part14/p15_dataagent_semantic_nl2sql_agent.md) on engineering delivery for an agent system. The appendix templates help verify assumptions, evidence, and delivery boundaries for these cases; they do not replace the project chapters.

A research result usually answers whether a method is effective. Engineering delivery must also establish whether inputs are stable, dependencies are explicit, results are reviewable, failures are diagnosable, versions are recoverable, data use is permitted, and another person can reproduce the result in an independent environment. Evidence of data leakage and the reproducibility crisis in machine-learning research shows why a final metric alone is insufficient (Kapoor and Narayanan 2023).

Table D-1 distinguishes these objectives. Tables D-2 through D-5 turn the book's data recipes and project cases into executable checks for assumptions, acceptance, and handoff.

## D.2 Three Delivery Objectives

Table D-1 distinguishes the three objectives, their minimum evidence, and claims that should not be made.

*Table D-1: Three objectives for engineering research results. Source: compiled by the authors.*

| Type | Primary objective | Minimum evidence | Claim that should not be made |
| :-- | :-- | :-- | :-- |
| Research reproduction | Verify the method and principal result | Data description, environment, implementation, metrics, and discrepancy analysis | Does not establish production stability |
| Engineering experiment | Determine whether the method can enter an existing system | Interface contract, cost, monitoring, rollback, and controlled comparison | Does not establish production readiness |
| Production delivery | Support long-running operation and transfer of responsibility | Access control, runbook, service objectives, alerts, incident response, and ownership | Must not generalize beyond validated scenarios |

The objectives may be pursued in sequence, but evidence accumulation cannot be skipped. Research reproduction may reduce data and infrastructure if differences from the study are disclosed. Engineering experimentation may alter the implementation if a comparable baseline is preserved. Production delivery additionally requires governance, operations, and exit mechanisms.

## D.3 Five-Stage Conversion Process

### D.3.1 Define the Problem and Claim Boundary

Extract the research question, inputs, outputs, assumptions, and evaluation procedure, then state the engineering problem separately. If the business objective, data distribution, or constraints differ, record them as new engineering assumptions rather than continuing to claim reproduction of the original study.

### D.3.2 Freeze Data and Experimental Conditions

Record provenance, permission, version, split, preprocessing, random seeds, environment, and hardware. Training, validation, and test collections require stable identifiers, along with deduplication, decontamination, and manual revision records. Datasheets for Datasets and Data Cards provide useful structures for documenting these conditions (Gebru et al. 2021; Pushkarna et al. 2022).

### D.3.3 Establish a Minimum Executable Path

First implement the shortest path that connects data preparation, the core method, and evaluation. Add parallelism, caching, serving, and automated tuning only afterward. The minimum path must complete one end-to-end run on controlled samples and produce an unambiguous success or failure signal.

### D.3.4 Verify Results and Failure Modes

In addition to aggregate metrics, compare data scales, task slices, random seeds, and critical parameters, and retain failed samples. When results differ from the paper, inspect problem definition, data, evaluation, implementation, and computational resources in that order rather than attributing the discrepancy immediately to the model or framework.

### D.3.5 Produce a Transferable Engineering Package

Ask a person who did not lead the implementation to run the minimum example in an independent environment. The package meets a basic handoff criterion only when that person can locate the data, install the environment, execute the entry point, interpret the result, and diagnose common failures.

## D.4 Assumption-Extraction and Mapping Template

Table D-2 converts research descriptions of tasks, data, methods, and conclusions into explicit engineering constraints.

*Table D-2: Mapping research descriptions to engineering constraints. Source: compiled by the authors.*

| Research description | Information to extract | Explicit engineering constraint |
| :-- | :-- | :-- |
| Task definition | Input, output, success criterion | API, schema, acceptance rule |
| Dataset | Provenance, version, split, license | Manifest, snapshot, usage boundary |
| Method | Core modules, dependencies, approximations | Module interface, configuration, alternatives |
| Experimental setup | Parameters, seeds, hardware, budget | Executable configuration, resource limit |
| Evaluation | Metrics, baselines, statistical method | Evaluation code, slices, thresholds |
| Research conclusion | Conditions under which the claim holds | Supported and unsupported commitments |

Before implementation, complete an assumption card that asks whether the data are obtainable, labels are reconstructible, the evaluation protocol is complete, resources are adequate, external services are replaceable, and undisclosed settings could affect the conclusion. Mark unresolved items as hypotheses to test; do not silently turn implementation choices into reported facts.

## D.5 Minimum Reproduction Plan

A minimum reproduction is not an arbitrary smaller experiment. It is the smallest closed loop that still tests the core mechanism. It should include the following elements and use Table D-3 to record acceptance:

1. A fixed data sample or reproducible construction script.
2. Locked dependencies and installation instructions.
3. One end-to-end entry point rather than an implicit sequence of commands.
4. The primary metric and baseline directly related to the claim.
5. Disclosure of known discrepancies, omitted components, and resource reductions.
6. At least one set of failed samples and its diagnostic record.

*Table D-3: Minimum reproduction acceptance table. Source: compiled by the authors.*

| Acceptance item | Pass condition | Evidence location |
| :-- | :-- | :-- |
| Data availability | Data can be obtained, rebuilt, or replaced by an explicit sample | Data statement, checksum, build script |
| Environment creation | A new environment can be installed from the instructions | Lockfile, container, or environment manifest |
| Executable path | One entry point completes data-to-evaluation processing | Run log and artifact manifest |
| Interpretable result | Difference from baseline has statistical and sample evidence | Metric and slice reports |
| Visible boundary | Unreproduced and incomparable items are disclosed | Limitations and differences statement |

## D.6 Engineering Expansion and Acceptance

After the minimum reproduction passes, an engineering experiment may add distributed processing, incremental updates, caching, restart recovery, access control, monitoring, cost gates, and version rollback. Preserve the minimum path as a regression baseline so infrastructure changes do not conceal changes in the method.

Table D-4 summarizes engineering priorities and typical risks for five common research types.

*Table D-4: Engineering priorities by research type. Source: compiled by the authors.*

| Research type | Engineering priorities | Typical risks |
| :-- | :-- | :-- |
| Retrieval augmentation | Parsing, indexing, evidence citation, version binding | Index drift, cache contamination |
| Generative models | Input protocol, quality gates, safety evaluation | Output instability, evaluation bias |
| Data cleaning | Rule versions, sampling, regression cases | Over-cleaning, long-tail loss |
| Federated learning | Participant protocol, communication, privacy boundary | Dropout, cost, unclear accountability |
| Agent systems | Tool permissions, state, trajectory replay | Unauthorized action, wrong invocation, state loss |

Acceptance should not be based on accuracy alone. It should include throughput, latency, resource use, failure recovery, data-version consistency, monitoring coverage, permissions, and human operational cost. Continuous integration, version management, and feedback loops are central to sustainable machine-learning operations (Kreuzberger et al. 2023).

## D.7 Standard Delivery Package

*Table D-5: Engineering delivery package for research results. Source: compiled by the authors.*

| Component | Required content |
| :-- | :-- |
| Problem and boundary statement | Objective, scope, and differences between the research claim and engineering objective |
| Data statement | Provenance, permission, schema, version, split, and construction process |
| Design statement | Modules, interfaces, dependencies, key trade-offs, and alternatives |
| Execution material | Environment, configuration, entry point, example command, and expected artifacts |
| Evaluation material | Baselines, metrics, slices, statistical method, and failed samples |
| Risk statement | Known limitations, security and compliance boundaries, and unsupported claims |
| Operations material | Monitoring, alerts, rollback, deletion, updates, and ownership |
| Change record | Version differences, reasons for corrections, and compatibility effects |

A repository may use `README.md`, `data/`, `src/`, `configs/`, `scripts/`, `eval/`, `reports/`, and `docs/`, although names may vary. Data, implementation, configuration, evaluation, and evidence should remain separated. When large files cannot be public, provide acquisition instructions, license terms, checksums, and minimum substitute samples rather than an unexplained empty directory.

Before handoff, perform an independent reproduction and record sign-off:

| Check | Result | Reviewer | Evidence link |
| :-- | :-- | :-- | :-- |
| Data and permissions confirmed | Pass/Blocked |  |  |
| Independent environment run succeeded | Pass/Blocked |  |  |
| Principal result is reviewable | Pass/Discrepancy/Blocked |  |  |
| Risks and limitations disclosed | Pass/Blocked |  |  |
| Maintenance and exit ownership defined | Pass/Blocked |  |  |

## D.8 Diagnosing Reproduction Failure

When reproduction fails, investigate in this order:

1. Confirm that the research question and engineering task still match.
2. Verify data provenance, version, split, and preprocessing.
3. Verify metric implementation, baselines, and statistical method.
4. Compare model, configuration, random seed, and environment differences.
5. Determine whether resource limits, parallelism, or numeric precision changed the result.
6. Record irreducible discrepancies as claim boundaries rather than selectively reporting successful runs.

If reproduction works only in the authors' original environment, treat that dependency as a delivery defect. If the result holds only for one data version or hardware platform, state those conditions explicitly. Engineering delivery does not require the removal of every discrepancy; it requires discrepancies to be locatable, explainable, and reviewable.

## References

Gebru T, Morgenstern J, Vecchione B, Vaughan J W, Wallach H, Daumé H, Crawford K (2021) Datasheets for Datasets. Communications of the ACM 64(12):86–92. https://doi.org/10.1145/3458723.

Kapoor S, Narayanan A (2023) Leakage and the reproducibility crisis in machine-learning-based science. Patterns 4(9):100804. https://doi.org/10.1016/j.patter.2023.100804.

Kreuzberger D, Kühl N, Hirschl S (2023) Machine Learning Operations (MLOps): Overview, Definition, and Architecture. IEEE Access 11:31866–31879.

Pushkarna M, Zaldivar A, Kjartansson O (2022) Data Cards: Purposeful and Transparent Dataset Documentation for Responsible AI. In: Proceedings of the 2022 ACM Conference on Fairness, Accountability, and Transparency, pp 1776–1826. https://doi.org/10.1145/3531146.3533231.

Sculley D, Holt G, Golovin D, Davydov E, Phillips T, Ebner D, Chaudhary V, Young M, Crespo J-F, Dennison D (2015) Hidden Technical Debt in Machine Learning Systems. In: Advances in Neural Information Processing Systems 28.
