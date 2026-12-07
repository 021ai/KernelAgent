# Optimization diagnostics

`signals/` handles device specifications, normalized metric names, and
bottleneck prompt records. `roofline/` interprets utilization and convergence.
`advice/` prepares diagnosis requests and retrieves optimization examples
from `zjlab_agent.knowledge.graph`.

Counter collection and subprocess execution live in `zjlab_agent.measurement`.
The knowledge graph reads its example sources from
`zjlab_agent.knowledge.triton_examples`.
