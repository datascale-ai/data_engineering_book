# Appendix B: Compliance and Release Checklist

## B.1 How to Use This Appendix

This appendix converts provenance, privacy, security, and release requirements into evidence-bearing engineering gates for ingestion, processing, training and evaluation, system launch, and public release. It does not replace legal advice. Personal information, important data, cross-border transfers, regulated sectors, and third-party permissions require review by the responsible organizational functions.

It operationalizes the governance methods in Part XI and can be used to check release conditions for the specialized datasets in Part XII and the privacy artifacts in Project 9 of Part XIV.

Every check should identify evidence, an owner, and a conclusion rather than merely marking a box.

*Table B-1: Common fields for compliance checks. Source: compiled by the authors.*

| Field | Required content |
| :-- | :-- |
| check_id | Stable, traceable check identifier |
| asset_or_system | Affected data asset, model, or system |
| requirement | Requirement to be satisfied |
| evidence | Contract, permission, scan, log, or approval location |
| owner | Person responsible for evidence and control implementation |
| reviewer | Person authorized to review or sign off |
| blocking_condition | Condition that prevents progression |
| disposition | Correct, isolate, restrict, accept risk, or terminate |
| status | Pending, in progress, passed, conditional, or blocked |
| reviewed_at | Review date and applicable version |

## B.2 Stage Gates

Use five gates: ingestion, processing, training and evaluation, release, and operation. Each gate needs explicit inputs, a signatory, and blocking conditions. Missing upstream provenance cannot be replaced by a downstream technical control. Table B-2 summarizes the minimum deliverables and typical blockers.

*Table B-2: Five gates and minimum deliverables. Source: compiled by the authors.*

| Gate | Minimum deliverables | Typical blocker |
| :-- | :-- | :-- |
| Ingestion | Source register, permission basis, acquisition rules, raw version | Unknown source, out-of-scope use, prohibited collection or retention |
| Processing | Classification, masking report, processing record, access policy | High-risk fields unidentified or irreversible processing unverified |
| Training and evaluation | Data version, contamination report, risk tests, usage boundary | Leakage, unclear test-set permission, uncontrolled sensitive output |
| Release | Data/model card, license, sign-off, withdrawal path | Missing provenance, restrictions, owner, or withdrawal mechanism |
| Operation | Access matrix, monitoring, incident response, change record | Unauthorized access, exposed credentials, no audit or stop mechanism |

## B.3 Ingestion Gate

Table B-3 checks provenance, permission, personal information, geography, and version boundaries before formal processing.

*Table B-3: Pre-ingestion checklist. Source: compiled by the authors.*

| Check | Question | Required evidence | Block and disposition |
| :-- | :-- | :-- | :-- |
| Source entity | Who supplied the data or where were they obtained? | Source statement, contact, acquisition entry point | Stop when chain of provenance is broken |
| Authorization | Are training, evaluation, redistribution, and commercial use permitted? | Contract, license, authorization, or terms snapshot | Narrow scope or obtain permission |
| Site rules | Does acquisition comply with robots.txt, terms, and access controls? | Rules snapshot, verification date, acquisition configuration | Pause on prohibition or material uncertainty |
| Personal information | Are personal, sensitive, or re-identifiable combinations present? | Classification, sample review, field inventory | Do not enter formal processing before classification |
| Sector and geography | Are important-data, sector, or cross-border restrictions involved? | Data map and applicability assessment | Isolate until requirements are established |
| Version freeze | Can a changing source be reconstructed? | Time window, checksums, raw snapshot | Do not promote an untraceable version |
| Minimization | Are only necessary fields and periods collected? | Purpose and field-selection record | Remove data unrelated to the stated purpose |

Treat “lawfully obtained” and “permitted for this use” as separate determinations. Public availability or research permission does not automatically permit model training, redistribution, or commercial use.

## B.4 Processing, Annotation, and Cross-Organization Collaboration

Table B-4 places the primary controls for processing, external services, and cross-organization work in one record.

*Table B-4: Processing and collaboration checklist. Source: compiled by the authors.*

| Check | Question | Required evidence | Block and disposition |
| :-- | :-- | :-- | :-- |
| Classification | Who may access raw, intermediate, and release layers? | Classification rule and access matrix | Deny access by default |
| De-identification | Does deletion, masking, pseudonymization, or anonymization match the risk? | Plan, samples, re-identification test | Prohibit downstream use when validation fails |
| Annotation environment | Do annotators see raw sensitive data? | Task slicing, display policy, audit logs | Minimize display and disable downloads |
| Processor | Are retention, reuse, and deletion terms of a third party explicit? | Processing agreement and deletion evidence | Do not upload when terms are unclear |
| Generative service | Are inputs sent to an external model or reused for training? | Terms, region, retention, opt-out setting | Keep sensitive data out of unapproved services |
| Cross-organization work | Are rights, duties, ownership, and exit mechanisms defined? | Collaboration agreement, data-use terms, responsibility matrix | Use only masked samples until boundaries are signed |
| Change control | Are cleaning, annotation, and synthesis rules traceable? | Rule versions, run logs, sampling results | Exclude irreproducible artifacts from formal releases |

Controlled experiments, joint research, and university collaboration share the same minimum controls: role-based access, masked or synthetic samples, restricted raw-data download, scanning of deliverables, and access revocation and data disposition when collaboration ends.

## B.5 Training and Evaluation Gate

Table B-5 verifies the data versions, permissions, contamination controls, and review evidence used for training and evaluation.

*Table B-5: Pre-training and pre-evaluation checklist. Source: compiled by the authors.*

| Check | Question | Evidence | Block and disposition |
| :-- | :-- | :-- | :-- |
| Data version | Which training, validation, and test versions are used? | Manifest, checksum, split record | Stop formal runs when version is unknown |
| Duplication and contamination | Do training data overlap tests, question banks, or public answers? | Scan report and exclusion list | Do not publish unexplained contaminated metrics |
| Evaluation permission | Is current use and result disclosure allowed? | License, agreement, disclosure restriction | Restrict to internal evaluation where required |
| Sensitive output | Does the model memorize, repeat, or infer sensitive information? | Attack tests, sampling, disposition record | Roll back data or model at the defined threshold |
| Automated judging | Are judge input boundary, bias, and stability validated? | Prompt version, human sample, agreement result | Do not replace review with a single automated score |
| Human review | Are reviewers protected from sensitive or harmful content? | Notice, access, support, opt-out process | Pause without appropriate controls |
| Reproducibility | Can metrics, environment, and evidence be independently checked? | Run manifest, logs, predictions | Do not use a non-reproducible result for sign-off |

## B.6 External Release Gate

Provide an asset description, version statement, usage boundary, and maintenance mechanism. Public datasets and benchmarks also need split, contamination, baseline, and leaderboard-governance documentation. Table B-6 provides the minimum sign-off form.

*Table B-6: External release sign-off. Source: compiled by the authors.*

| Field | Required content |
| :-- | :-- |
| asset_name | Dataset, benchmark, model, or system name |
| release_version | Version and checksum |
| owner | Data, evaluation, and operational owners |
| source_and_license_check | Provenance, permission, and third-party-material conclusion |
| privacy_and_security_check | Masking, sensitive-information, and security-test conclusion |
| contamination_check | Training/evaluation contamination conclusion |
| documentation | Data/model card, instructions, and change record |
| baseline_and_reproduction | Baselines, environment, and reproduction material |
| restrictions | Prohibited uses, geography, access, or redistribution limits |
| rollback_path | Access suspension, withdrawal, and user notification path |
| approval | Signatory, date, and conditions |

A leaderboard additionally needs rules for submission format, resource disclosure, repeated submissions, manual review, contamination or cheating, removal, and appeal.

## B.7 System Launch and External Dependencies

Table B-7 covers identity, credentials, external interfaces, and stop mechanisms that most often block launch.

*Table B-7: System-launch checklist. Source: compiled by the authors.*

| Check | Question | Blocking condition |
| :-- | :-- | :-- |
| Identity and access | Are least privilege, separation of duties, and periodic revocation implemented? | Shared privileged accounts or unrecovered access |
| Secrets | Are secrets managed and excluded from logs? | Plaintext credentials in code, data, or logs |
| Input and output | Are unauthorized requests, prompt injection, and sensitive output controlled? | High-risk path lacks detection, refusal, or human takeover |
| External services | Are provider, region, retention, and availability explicit? | Unknown data flow or inapplicable terms |
| Geography | Do data, logs, or backups cross controlled regions? | Transfer before applicability review |
| Audit and observation | Are access, changes, releases, and rollback recorded? | Owner or affected version cannot be identified |
| Degradation and stop | Are rate limiting, isolation, rollback, and stop switches available? | Incident cannot be contained quickly |

## B.8 Incident Response and Withdrawal

An incident plan should cover detection, classification, containment, notification, correction, recovery, and postmortem. Public assets also require an executable withdrawal path that suspends downloads, revokes credentials, marks affected versions, publishes corrections, and notifies known users. Table B-8 gives the minimum incident-ledger fields.

*Table B-8: Minimum incident ledger. Source: compiled by the authors.*

| Field | Content |
| :-- | :-- |
| incident_id | Unique identifier |
| detected_at | Detection time and channel |
| affected_assets | Affected data, models, systems, and versions |
| risk_level | Impact scope and risk level |
| containment | Isolation, takedown, or access revocation |
| evidence | Logs, samples, alerts, and external notices |
| root_cause | Direct and systemic causes |
| remediation | Correction, rerun, rerelease, and verification |
| notification | Regulatory, partner, or user notification |
| closure | Closure condition, owner, and review date |

Source complaints, successful re-identification, test-set leakage, public sensitive samples, anomalous bulk download, access bypass, or unexplained metric jumps should trigger isolation and human review before release expands.

## B.9 Final Sign-Off

Business or research, data, and security or compliance owners should jointly confirm release. Conditional approval must state conditions, expiration, and remediation owner; “known risk” is not an indefinite waiver. Table B-9 records the final decision.

*Table B-9: Final sign-off record. Source: compiled by the authors.*

| Gate | Result | Key evidence | Conditions | Owner | Review date |
| :-- | :-- | :-- | :-- | :-- | :-- |
| Ingestion |  |  |  |  |  |
| Processing |  |  |  |  |  |
| Training and evaluation |  |  |  |  |  |
| Release |  |  |  |  |  |
| Operation |  |  |  |  |  |

## References

European Union (2016) Regulation (EU) 2016/679 (General Data Protection Regulation). https://eur-lex.europa.eu/eli/reg/2016/679/oj.

NIST (2020) NIST Privacy Framework: A Tool for Improving Privacy through Enterprise Risk Management, Version 1.0. https://doi.org/10.6028/NIST.CSWP.01162020.

NIST (2023) Artificial Intelligence Risk Management Framework (AI RMF 1.0). https://doi.org/10.6028/NIST.AI.100-1.

Cyberspace Administration of China et al. (2023) Interim Measures for the Management of Generative Artificial Intelligence Services. https://www.gov.cn/zhengce/zhengceku/202307/content_6891752.htm.

Standing Committee of the National People's Congress (2016) Cybersecurity Law of the People's Republic of China.

Standing Committee of the National People's Congress (2021a) Data Security Law of the People's Republic of China.

Standing Committee of the National People's Congress (2021b) Personal Information Protection Law of the People's Republic of China.
