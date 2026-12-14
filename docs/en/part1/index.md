# Part I: Overview and Infrastructure

## Positioning

Part I establishes the shared conceptual framework for the whole book. It explains the objects, boundaries, quality goals, core cost items, and infrastructure layers of large-model data engineering. It is not centered on a single tool or model. Instead, it starts from the data lifecycle and explains why data has become the common constraint behind model capability, cost, and risk control.

In the published structure, this part has three functions. Chapter 1 introduces the background and paradigm shift, explaining why large-model development must move from a model-centered view to joint governance of data and systems. Chapter 2 establishes the quality language used throughout the book, turning noise, duplication, contamination, bias, missingness, and freshness into measurable, reviewable, and enforceable engineering indicators. Chapter 3 maps the quality framework to infrastructure, explaining how ingestion, processing orchestration, storage, indexing, evaluation operations, governance, and security jointly support training and applications.

## Learning Objectives

After reading this part, readers should be able to:

- Explain the key differences between large-model data engineering, traditional data warehouses, and traditional machine-learning data processing.
- Identify the different quality goals of pre-training, instruction tuning, preference alignment, and RAG applications.
- Map common data issues to detectable quality indicators, governance actions, and rollback strategies.
- Draft an initial AI-native data stack and cost-governance plan based on team scale and training goals.

## Terminology Conventions

This part uses "large-model data engineering" as the broad term for lifecycle activities around data for training, alignment, application, and governance. It uses "large language model (LLM)" for a foundation model trained on large-scale language corpora for general or domain language tasks, and "LLM data engineering" when the discussion specifically concerns that model class. It uses "data lifecycle" to describe the continuous process of acquisition, cleaning, annotation, evaluation, launch, feedback, and retirement. It uses "AI-native data stack" to describe data infrastructure that serves large-model training and applications. The pre-training corpora, supervised fine-tuning (SFT) data, preference data, retrieval-augmented generation (RAG) corpora, agent trajectories, and data products discussed in later parts should all be understood through this part's frameworks for data quality, cost governance, and risk boundaries.

## Chapter Relationships

Chapter 1 introduces the book's core proposition: data quality, scale, and diversity interact with model architecture, training methods, and compute budgets to shape the boundary of model capability. Chapter 2 answers the question "How do we judge whether data is usable?" and provides quality scorecards and governance gates. Chapter 3 answers "What infrastructure carries these governance actions?" and places the later chapters on cleaning, alignment, RAG, DataOps, and compliance into one architecture.

## Full Book Contents

1. [Part I: Overview and Infrastructure](../part1/index.md)
2. [Part II: Text Pre-training Data Engineering](../part2/index.md)
3. [Part III: Multimodal Data Engineering](../part3/index.md)
4. [Part IV: Instruction Fine-tuning and Preference Data](../part4/index.md)
5. [Part V: Synthetic Data Engineering](../part5/index.md)
6. [Part VI: Reasoning and Agent Data Engineering](../part6/index.md)
7. [Part VII: Application-Level Data Engineering](../part7/index.md)
8. [Part VIII: Data Operations and Platform Development](../part8/index.md)
9. [Part IX: Data Assets, Data Products, and Data Contracts](../part9/index.md)
10. [Part X: Intelligent Data Engineering and Data Engineering Agents](../part10/index.md)
11. [Part XI: Privacy Compliance and Data Security](../part11/index.md)
12. [Part XII: Specialized Datasets and Multimodal Data Engineering Practice](../part12/index.md)
13. [Part XIII: Open-source LLM Data Engineering Recipes and Paradigms](../part13/index.md)
14. [Part XIV: Practical Projects](../part14/index.md)

## Part Contents

- [Chapter 1: Data Revolution for Large Language Models](ch01_data_change.md)
- [Chapter 2: LLM Data Lifecycle and Quality Assessment Framework](ch02_quality_framework.md)
- [Chapter 3: AI-Native Data Stack and Cost Governance](ch03_data_stack.md)

## Suggested Reading Order

- Start with Chapter 1 to understand how data quality, scale, and mixing interact with models, compute, and training methods to shape capability limits.
- Then read Chapter 2 to master the data lifecycle, quality layers, and evaluation framework.
- Finally read Chapter 3 to ground the framework in platforms, compute, storage, and cost governance.
