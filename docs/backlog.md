## Data Validation — Future Improvements

- Negative unit tests for individual validation checks.
- Execution replay validation using temporary episodes.
- Systematic acquisition fault injection study.
- Measure fault detection rates and false positives.
- Image-to-state consistency validation.
- Optimize validation performance and redundant disk reads.
- Establish acceptable acquisition quality thresholds based on empirical observations.



## Terminology and Namespace Refactoring

**Objective:** Separate data collection terminology from learning experimentation terminology.

### Data Acquisition Hierarchy
Collection Protocol → Session → Episode

### Policy Learning Hierarchy
Dataset → Experiment → Run → Checkpoint → Evaluation

### Pending Changes
- Rename collection experiment to collection protocol.
- Rename configuration files and associated identifiers.
- Update DataCatalog interfaces and metadata schemas.
- Update Flask API endpoints and dashboard terminology.
- Plan backward-compatible migration of existing recordings.
- Preserve configuration hashes, provenance and historical metadata.

### Design Constraints
- A dataset can contain episodes from multiple collection protocols.
- A dataset can support multiple learning experiments.
- An experiment can have multiple independent runs.
- Each run preserves its configuration snapshot, checkpoints and results.

**Priority:** Low.

**Implementation:** Deferred until after establishing the first end-to-end learning baseline.

## Data quality and policy diagnostics
- Demonstration vector fields: State-conditioned movement direction, magnitude and variance.
- Human click distributions: Spatial and radial click probabilities.
- Undesirable behavior analysis: Quantify, localize and investigate undesirable actions.
- Policy vector field evolution: Compare predicted movement across checkpoints, target locations and radii.
- Human vs. learned behavior: Compare demonstration and policy vector fields.

## Observation and Action Representation Studies

### Motivation

The current observation space normalizes absolute positions and relative
displacements using workspace dimensions. Target radius is normalized
using the smaller workspace dimension. Output movements remain in pixels.

Experimental results suggest that the policy has learned proximity-dependent
clicking but struggles with precise target boundaries, particularly for
smaller targets.

### Research Questions

- Does observation normalization improve training and rollout performance?
- Does target-relative normalization improve spatial precision?
- Are absolute positions necessary for learning navigation?
- Does normalizing movement outputs improve optimization?
- Can improved feature representation reduce the need for additional
  training samples?

### Proposed Experiments

- [ ] Raw pixel observations without normalization.
- [ ] Workspace-normalized observations (current baseline).
- [ ] Uniform spatial scaling to preserve Euclidean geometry.
- [ ] Relative displacements normalized by target radius (dx/r, dy/r).
- [ ] Add radius-normalized Euclidean distance (d/r).
- [ ] Add signed distance to target boundary (d-r).
- [ ] Relative observations only, removing absolute positions.
- [ ] Normalize output movement displacements and convert back to pixels
      during execution.
- [ ] Investigate how input and output scaling affects the relative
      contribution of movement and click losses.

### Evaluation Metrics

- Target reach rate.
- Task success rate.
- Correct click percentage.
- Incorrect clicks per episode.
- Radial distribution of incorrect clicks.
- Performance across different target sizes.
- Trajectory efficiency and movement stability.
- Policy movement vector fields.
- Spatial click probability distributions.
- Training convergence and variability across seeds.

### Experimental Controls

- Reuse the same human demonstrations and dataset split.
- Keep synthetic samples unchanged.
- Change one representation variable at a time.
- Evaluate across multiple training seeds.
- Use identical rollout validation scenarios.
- Reserve a fresh independent test set for final comparisons.

### Expected Outcome

Identify which observation and action representations simplify learning,
improve spatial generalization and enable more precise action execution
without requiring additional demonstrations or model complexity.

### Status

Backlog. Planned for a subsequent research milestone.
All proposed improvements remain unvalidated hypotheses.