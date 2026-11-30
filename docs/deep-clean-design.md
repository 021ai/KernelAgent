# Deep cleanup design

Comparison source: KernelAgent at `e0647170da36ef9b059ac0bd3d60103aa4ed378b`. Fork baseline: `dev-clean` at `a1a336c`. Preserve upstream notices and document modifications alongside the fork's contributions.

## Fuser pipeline and dispatch

```text
resolve backend and platform; reject an incompatible pair before creating files
select the requested dispatch model, or the existing level-based default
extract into a new run directory under the explicit output root or .fuse
resolve dispatch concurrency using the shared parser
  auto -> number of subgraphs, with a minimum of one
  numeric -> positive integer; unreadable or invalid input -> one
dispatch subgraphs into kernels_out using the requested per-test timeout
compose in compose_out using the dispatch summary and verification setting
return the existing result keys and paths
```

Preserve the public Python function, CLI arguments, backend choice, stage ordering and artifact names. Wire `--out-root` and an explicitly provided `--test-timeout-s` through to the stage that uses each option. Keep the existing CLI timeout when the per-test option is omitted.

## Beam search

```text
expand parents in rank order and enumerate bottleneck, model and sample in order
for each successful worker result, construct and persist the compatible program entry
  recover missing PTX fingerprint from the previous beam for identical source
combine the previous beam and new entries
keep the fastest representative of each known fingerprint; keep unknowns individually
rank survivors by runtime with the existing stable tie order and retain the top N
save history and report the best verified worker result
```

Preserve candidate dictionary fields, worker dispatch order, database records, ID format, timing and fingerprint semantics.

## Search history persistence

```text
snapshot the current program records using the existing JSON schema
write a temporary file beside the target and close it after serialization finishes
atomically replace the target with the completed file
if serialization or replacement fails, remove the temporary file and retain the target
read existing history using the original schema and default values
```

The manager owns writes. Overlapping saves each publish a complete snapshot, and the last replacement wins. The same write operation works on POSIX and Windows without opening or truncating an existing history file before serialization.

## Platform context, contract resource and publishing

```text
choose the runtime start method from environment, config and platform defaults
validate it with the same policy used for configuration files
require spawn for MUSA and XPU; report host-incompatible methods at startup
get Lock, Event, Queue and Process from the single selected context

ship the contract schema next to its reader and preserve its exact bytes
serialize governance documents with UTF-8 and LF on every host
compute the frozen config checksum from the exact bytes written to disk
discover runtime packages and preserve the existing console entry points
verify the wheel in an environment that imports modules outside the source tree
```

Keep default CUDA factories, configuration hashes and task contract metadata. Archive generated smoke files through the existing Git baseline and retain the scripts that recreate them. Repository-only research scripts can continue to use checkout fixtures.
