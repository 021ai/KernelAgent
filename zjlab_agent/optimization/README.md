# Kernel optimization

`search_session.py` runs the optimization loop. `candidate_evaluation.py`
initializes the per-candidate worker.

- `execution/` runs candidate attempts, verification, and measurement.
- `search/policies/` chooses candidates and updates the leaders after a round.
- `search/archive/` stores measured programs and handles snapshot persistence.
- `search/legacy/` serves callers of the earlier mutation and sampling API.

The execution code uses `zjlab_agent.measurement` for benchmarks and profiles
and `zjlab_agent.diagnostics` for bottleneck and Roofline decisions.
