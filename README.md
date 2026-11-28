# RoboDF

**Robotics Data Flywheel — an end-to-end research platform for data-centric robot learning.**

RoboDF connects demonstration collection, dataset construction, policy training, rollout evaluation and behavioral diagnosis in a reproducible workflow. The goal is to understand what experience a robot needs to acquire a capability, why a learned policy fails, and how targeted data interventions can improve it.

## Current experimental environment

A cursor must navigate to a randomly positioned circular target and click inside it. This deliberately simple environment isolates learning problems before introducing physical dynamics, sensor uncertainty and hardware constraints.

![Stationary target task schematic](media/environment_overview.png)

*Illustrative environment schematic (640 × 480 workspace, target radius 10–40 px), not a captured rollout.*

## The data flywheel

```mermaid
flowchart LR
    A[Collect] --> B[Validate and curate]
    B --> C[Train]
    C --> D[Evaluate and deploy]
    D --> E[Diagnose]
    E --> F[Design data intervention]
    F --> A
    F --> B
```

The platform supports synchronized state/action/observation recording, episode cataloging and integrity checks, temporal alignment, versioned datasets and sample provenance, configurable observation representations, synthetic augmentation, behavior cloning, checkpoint management, seeded rollouts, interactive deployment and research dashboards.

## Milestone 1 — From 0% to 48% task success

Using 40 human demonstrations, four dataset versions and the same fundamental shared MLP design and loss formulation, we explored how representation, targeted synthetic data and checkpoint selection affect behavior.

![Experimental results](media/results_summary.png)

| Experiment | Intervention | Highest reach | Highest success |
|---|---|---:|---:|
| E01 | Human baseline | 17% | 0% |
| E02 | Relative spatial features | 37% | 0% |
| E3 | 500 synthetic clicks | 37% | 1% |
| E04 | 5,000 synthetic clicks | 49% | 48% |

Each metric is the maximum across five evaluated checkpoints on a common 100-episode rollout benchmark; maxima need not occur at the same checkpoint. Incorrect click curation was deferred. Results use one training seed; independent rollout testing is pending.

### What we learned

**Observation representation matters.** Adding signed relative target coordinates increased the highest observed reach rate from 17% to 37%, but did not introduce clicking. The input dimension increased from five to seven while the hidden architecture remained unchanged.

**Rare actions need targeted supervision.** Only 49 of 9,257 human training samples contained a click (0.53%). Adding independent, stationary click samples uniformly inside targets increased the positive proportion to 5.63% with 500 samples and 35.41% with 5,000 samples. The larger intervention produced a useful clicking policy. This also changes movement supervision and optimizer updates per epoch, so the effect cannot be attributed solely to class balancing.

**Offline validation loss is not sufficient for selecting a policy.** The lowest-loss checkpoint of E04 completed 6% of rollouts, while epoch 75 completed 48%, including 48 of 49 episodes reaching the target.

![Checkpoint progression](media/checkpoint_progression.png)

*Same run, same 100 rollout scenarios. Epoch 75 was selected retrospectively; these scenarios now serve as rollout validation, not independent test data.*

**Behavioral diagnosis guides the next data intervention.** The final E04 checkpoint learned a localized click region, but the region extends outside the target and does not scale reliably with its radius or position.

![Measured click probability heatmaps](media/click_heatmap_final.png)

*Actual model outputs for a target at (320, 240), radius 25 px, comparing epochs 3 and 100. White dashed circle indicates the target boundary. This is not the selected epoch 75 policy.*

Observed movement failures include overshooting without recovery, edge trapping, stagnation and shrinking spiral trajectories. Unintended attractors remain a hypothesis to investigate, not a confirmed mechanism.

## What's next

| Learning research | Infrastructure development |
|---|---|
| Expert-only vs mixed demonstrations | Data enrichment and annotation workflows for retraining |
| Demonstration quantity and state-space coverage | Expanded preprocessing and dataset filtering |
| Movement vector fields and recovery | Dataset slicing and merging |
| Click boundary refinement | Clear data lineage across source datasets, annotations and derived datasets |

The next infrastructure milestone focuses on turning collected and evaluated data into curated training datasets. Each enrichment, filtering, slicing or merging operation should preserve traceability to its source data and transformation configuration, enabling reproducible retraining.

The research progresses from stationary targets to moving targets, motion uncertainty, simulated differential-drive robots and physical Mobott. Imitation learning, reinforcement learning and hybrid approaches will be compared using common evaluation contracts. Infrastructure development follows research requirements.

## Repository layout

```text
configs/            Experiment and dataset configurations
src/core/           Environment and task abstractions
src/data_acquisition/  Collection and recording
src/data_factory/   Cataloging, validation and analytics
src/preprocessing/  Dataset construction and augmentation
src/policies/       Policy architectures and training
src/evaluation/     Closed-loop evaluation
src/visualization/  Interactive deployment
experiments/        Research and diagnostic scripts
docs/               Engineering and research notes
media/              Static figures and demonstrations
tests/              Unit and integration tests
```

## Getting started

```bash
pip install -r requirements.txt
python collect.py --help
python factory.py
```

Use `python preprocess.py --help`, `python train.py --help`, `python evaluate.py --help` and `python deploy.py --help` to inspect the experiment interfaces. Training and evaluation require locally generated datasets and checkpoints.

## Status

Active research prototype, not a production-scale robotics service. The aim is to develop transferable infrastructure, experimental methodology and practical understanding of robot learning.
