# Deep cleanup design

Comparison source: KernelAgent at `e0647170da36ef9b059ac0bd3d60103aa4ed378b`. Fork baseline: `dev-clean` at `a1a336c`. Preserve upstream notices and document modifications alongside the fork's contributions.

## Full refactor plan

The objective is to replace inherited first-party implementations throughout the
project while preserving externally observable generation, verification, search
and benchmarking behavior. Track the requested end state of at most one or two
unexplained exact implementation matches. Keep upstream and third-party notices
with any retained material. The main-tree audit includes examples, tests and
resources. Earlier checkpoints cover the Oink source while it lived in the
main repository.

| Phase | Work | Evidence required before sign-off |
| --- | --- | --- |
| 0. Baseline | Freeze the official and development revisions, the current implementation, and the two audit inventories. Record device coverage. | A reproducible file and function comparison. Import renames and relocation are normalized. Record exact, changed, removed, and carried-forward items. |
| 1. Execution and history | Replace the GPU worker scheduling and result-collection code, benchmarking adapters, search history and bottleneck diagnosis. Keep the existing public methods and formats. | Process tests for MUSA spawn, cancellation, worker failure and result ordering. History snapshots replay with the same ordering, schema and PTX identity. Fixed prompts and profiler reports give the same output. |
| 2. Remaining first-party modules | Review exact matches in both inventories and select concrete implementation changes by responsibility. Record retained interfaces, fixtures, data and hardware work. | Each decision has a traceable path and symbol. Representative fixed responses preserve prompts, retries, candidates, artifacts and termination. |
| 3. Device implementations | Defer the Oink Blackwell plugin and hardware suite to a separate project. Prioritize its device-independent code, then replace GPU operators by family when suitable validation hardware is available. Continue MUSA coverage for shared paths. | CPU fixtures for the offline Oink tools, numerical and performance results on MUSA, and a separate Blackwell acceptance run on matching hardware before shipping the optional plugin. |
| 4. Release audit | Review every residual row, remove superseded production implementations once covered, and record each intentional retention and its source. Check the installed wheel and all shipping resources. | Final whole-tree file and function inventories, reviewed near matches, full regression, installed entry points, and device evidence. The exact-match target supplements implementation provenance and behavior. |

### Residual match review

Freeze both exact-match lists before changing a module. Record the current
path, exact symbols, and reason for retention or replacement in the
[review at the run-log checkpoint](exact-match-review.md). The retained file
and function counts are separate. A file can expose a stable interface and
contain a method eligible for consolidation.

- Keep package markers, public signatures and reference datasets when their
  compatibility or reproducibility depends on the current shape. Preserve
  source notices and stable behavior.
- Keep correctness and configuration fixtures as comparison evidence.
  Check device kernels and embedded code examples on matching hardware
  before replacing them. Preserve the separate Oink archive.
- For production matches, identify duplicated logic, lifecycle problems,
  or obsolete internal paths before editing. Review imported compatibility
  adapters and remove them only when their consumers have migrated.
- Start with the GPU specification lookup and console inventory, Roofline
  result serialization, and provider client reuse. Then review search
  bookkeeping, prompt assembly, and remaining console callbacks.
- After each group, rerun the official comparison and its frozen checkpoint.
  Record which definitions changed and which still match intentionally.
  Release review tracks the raw matches and the unexplained implementation
  matches against the one-or-two target.
- Track progress against the original implementation queue separately.
  Use the [current residual audit](exact-match-review.md#current-residual-audit)
  to review legacy search exports, the dry-run backend, active compatibility
  methods and near matches. The shipping decision for retained reference
  and hardware material is part of the full-tree review.

### Execution record

- Baseline for this plan. At official revision `e064717`, the current tree has
  88 of 149 Python files and 924 of 1,099 functions or methods with exact AST
  matches after normalization. Oink accounts for 456 matching definitions.
  MUSA is available on the host. Blackwell hardware is unavailable here.
- Start phase 1 with shared worker lifecycle and search-history persistence.
  Then work through remaining modules from the two inventories. Update the
  order when evidence changes, keeping the objective and sign-off criteria.
- Preserve source backend and target as independent settings. Verify MUSA
  generation and timing on hardware, and report mocked or real CUDA coverage
  separately.

### Target selection and package layout plan

1. Freeze the source inventory and review the open device and backend
   boundaries. Preserve validation order, supported combinations, default
   settings, and the accepted benchmark and launch interfaces.
2. Consolidate the repeated target checks in the generation agent, prompt
   manager, and fusion pipeline. Compare their resolved targets, errors,
   requests, and artifacts before relocating implementation files.
3. Place device configuration, source backends, and device runtime utilities
   under `zjlab_agent.targets`. Update internal imports, keep compatibility
   imports for the public module paths, and trace the relocated functions
   in the source audit.
4. Verify the complete change with regression tests, a clean wheel build,
   an installed import and resource check, and MUSA device tests. Publish
   the per-file and per-definition inventories after validating compatibility
   and the new module locations.

### Prompt assembly and package layout plan

1. Consolidate the MUSA operator-family rules used by template selection
   and knowledge retrieval. Preserve their individual fallback behavior,
   output ordering, and the knowledge character budget.
2. Replay generation, test, refinement, and optimization prompts before
   changing the module layout. Check backend-specific templates, overrides,
   reload behavior, and the bundled knowledge files.
3. Place template selection, prompt rendering, context analysis, and
   knowledge retrieval in `zjlab_agent.prompts`. Migrate internal imports
   and keep compatibility imports and the existing package resource paths.
4. Check the built wheel, compare prompt bytes, run regression and MUSA
   tests, and publish the updated file and definition inventories.

### Search, measurement, and knowledge layout plan

1. Freeze the source inventory and preserve the search, benchmark, profiler,
   and diagnosis contracts while relocating implementation modules.
2. Group search and its archive and policies under optimization. Place
   benchmark execution, NCU collection, and shared counter reports under
   measurement. Group diagnostic advice, signals, and Roofline analysis
   separately from the knowledge graph and its source material.
3. Resolve prior imports to the canonical module objects and relocate
   runtime and wheel resources with their consumers. Check the benchmark
   subprocess, saved import references, and knowledge-example loading.
4. Replay search, diagnosis, and artifacts. Build the wheel, exercise MUSA
   verification and timing, and publish the source and path comparisons.

### Latest checkpoint

- Phase 0 is reproducible through the repository audit command below, using
  the official checkout or a frozen source tree. The current audit covers
  460 files across 67 baselines. Against `e064717`, it reports zero of 149
  exact Python file matches and one of 1,099 matching definitions. The separate Oink archive
  checkpoint reduced the totals to 51 files and 275 definitions.
- Phase 1 replaced the shared optimization worker pool, search-history reads
  and queries, the NVIDIA measurement adapter, and diagnosis metric selection.
  Fixed inputs matched 44 history cases and four diagnosis requests. MUSA
  spawn drained large mock results, and an MTT S5000 worker rebuilt and
  verified the generated ReLU and returned three timing windows.
- Phase 2 started with Relay request construction and response decoding.
  Keep moving through first-party modules while Blackwell validation is pending.
  Native CUDA correctness and performance remain phase 3 gates. The separate
  Oink archive needs its own Blackwell acceptance run.

```bash
python scripts/audit_source_refactor.py   --baseline upstream_e064717=../KernelAgent-upstream
```

Supply one `--baseline NAME=PATH` per additional frozen tree to keep all
comparisons in both TSV reports. Set `--output-dir` to write them elsewhere.

### Phase 2 slice 1

```text
choose fusion model transport once for both generation and shape extraction
keep Responses streaming by default and honor an explicit Chat Completions setting
parse the shape reply, group equivalent graph specifications and publish the ordered result
retain request defaults and output contracts for Anthropic and proxy discovery
```

Pin prompt text, explicit subgraph IDs, aggregation order, and duplicate counts
with fixed responses. Use stable IDs for subgraphs where the provider omits one.

The first phase 2 slice now shares the fusion request path between generation
and shape extraction. It moves parsing and aggregation into the subgraph
specification module, preserves explicit identifiers, and derives stable IDs
when the model omits them. It also replaces Anthropic message adaptation and
proxy discovery. The updated audit covers 426 files. Against the official
baseline, 84 of 149 Python files and 899 of 1,099 definitions match exactly
under the same normalized AST comparison.

### Phase 2 slices 2 and 3

Generation and verification now share provider response metadata, continuation
turn construction, code extraction diagnostics and native MUSA wrapper checks.
Seed continuation sends the accumulated text in one assistant message. Worker
refinement retains each assistant segment in the thread. Seed format repair
and next-round worker regeneration keep their existing budgets and artifacts.

A fixed endpoint reproduced both generation and refinement requests, four
output artifacts and the two-round result. A three-segment MUSA replay matched
six requests, four bundle sources and four truncation diagnostics. An MTT S5000
rebuilt the previously generated GPT-6.2 Sol ReLU, passed its generated and
independent tests, and returned three finite timing windows.

The four Gradio entry points share address parsing and server startup. The
catalog keeps each entry point's existing roots, order and labels while
consolidating Python problem discovery and path deduplication. Startup banners
now report a common address format. Twelve simulated launches matched the
previous launch options for defaults, overrides and TLS. The wheel contains
the shared modules and all four entry point declarations.

Review the remaining duplicate implementations in the console callbacks and
platform adapters using the two inventories. Keep the Oink comparisons
visible through the hardware-specific phase.

### Blackwell Oink archive

The main project focuses on generating, verifying and optimizing kernels for
multiple target platforms. The optional Blackwell plugin, vLLM registration,
dedicated tests and historical benchmark assets now live in the sibling
workspace folder `../KernelAgent-blackwell-archive/oink`, relative to the
main checkout. The archive retains the standalone package, license and
instructions for running its acceptance suite on a Blackwell host.

The main audit compares 407 source files and retains the older baselines.
The `before_oink_archive` snapshot records the previous in-repository layout.
The 14 Python file matches and 356 definition matches that left the totals
belong to the archived material. The source audit records their removal from
the main tree.

### Phase 3 Blackwell isolation and Oink tools

This checkpoint first moved the optional plugin, GPU implementations,
historical results and hardware acceptance suites to `deferred/blackwell/oink`.
The default test run then still exercised host-side Oink contracts, benchmark
data processing and dry-run planning. The later archive move took those tests
out of the default suite. Historical GPU results await verification on matching
hardware.

The audit for that checkpoint mapped old Oink paths to the deferred tree and
included their implementations in the totals. The location change preserved source
and license notices. The benchmark tools now share a saved-results reader,
reduce bandwidth samples by shape, and render Markdown from that data. A
declared suite generates the GPU benchmark commands and supports CPU dry runs.

Against `e064717`, the archive contains 23 exact Python file matches and 440
exact definitions. Before this work Oink had 24 and 456 respectively. Fixed
inputs reproduced the original Markdown, SVG, and both benchmark command
plans. Main wheel and source distribution checks excluded the deferred
project. The independently built Oink wheel preserved its vLLM entry point.

### Oink benchmark harness consolidation

The eight deferred benchmark entry points now use separate modules for device
metadata and timing, workload shapes, numerical verification, and result
serialization. RMSNorm backward shares the argument parsers, timing helper and
CSV writer used by the other benchmarks. DeepSeek-V3 grids share one builder
and retain their operator-specific widths and original iteration order.

Numerical verification caps retained percentile samples as blocks arrive and
accepts empty blocks without changing the accumulated result. CPU fixtures
matched previous error statistics, shape grids, timing arguments, and CSV and
JSON output. Blackwell kernels remain deferred for device acceptance. The Oink
audit now reports 14 exact Python file matches and 403 exact definitions
against `e064717`.

### Shared Oink measurement fields and platform diagnostics

Seven Oink benchmark entry points now build throughput fields through a shared
writer module. The paired Oink and Quack helper preserves the field sequence and
omits optional comparison fields when Quack is unavailable.

MUSA and CUDA explicitly share the normalized utilization and RAG adapters.
The NVIDIA module retains compatibility imports for both adapters. Their
delegates initialize on first use, and the registry declares all three
component implementations together by optimization role. Dry-run components
share context handling and a single path for placeholder timing.

The audit records both moves and reports 14 exact Python files and 400 exact
definitions in Oink, with the Blackwell GPU source still pending hardware
acceptance.

### Oink host-side milestone

The eight benchmarks share input parsing, timing and result assembly. Their
numerical checks use a common row-comparison path, preserving the original
operator formulas, tolerances, output order and optional Quack behavior.
CUDA Graph warmup and output lifetime are managed by the timing adapter.
All four offline plot presets use a common manifest.

The standalone plugin keeps its vLLM registration entry and opt-in settings.
Its runtime probe sits in the device-support module. ATen captures both
native fallbacks before installation and rolls back a partially installed
library before another attempt. Unregister explicitly releases the library.

The host stage is complete. Forty-eight CPU-simulated benchmark configurations
matched previous numerical metrics, timing dispatch and result order. Four SVG
outputs matched byte for byte, nine host regression tests passed, and both
wheels were built. The 13 Blackwell kernel files and the two HBM device kernels
are preserved for the separate hardware stage.

The normalized official audit counts 356 Oink definitions with exact matches.
Of those, 317 are device implementations, nine are hardware-test definitions,
and 30 remain in the host source. The host residuals include operator-specific
traffic formulas, native and Quack compatibility calls, and chart utilities.
This checkpoint's audit included the deferred material.

### Console model selection and run state

Generation and fusion share a model catalog with the existing labels and
provider order. Listing built-in providers uses their display names directly.
The Grok console path uses the credential variable its provider expects.

The four console callbacks share one credential scope. Jobs within a process
take turns while workers may inherit process environment values. The scope
restores the original credential on failure and completion.

The optimization UI reads manager and worker progress through a separate
state module. A worker log offset follows the text stream position, preserving
new UTF-8 log text across polls. Twenty-eight fixed log cases reproduced the
previous display in both manager and worker round modes.

### Search round feedback and strategy persistence

Beam and Greedy share worker result persistence and failure logging. Beam
retains source-based fallback fingerprints and stable PTX survivor ordering.
Greedy records each candidate against the incumbent at the time that outcome
is processed. Both save the program history after a completed result batch.

The strategy catalog owns the supported option names and constructor defaults.
The session delegates worker feedback, winner reporting, and selection of the
fastest measured improvement profile to the round module. Worker dispatch and
the session's target-improvement stop remain at the same boundaries.

### Fusion artifacts, event journaling and benchmark argument binding

Fusion uses the same bounded readers for worker diagnostics and console
previews. The extraction stage and console share winner-code loading. ZIP
downloads are built beside their destination and published after writing
finishes. The console renders summaries in a dedicated module.

Responses streaming delegates periodic writes and final flush to a JSONL
journal. Composition and refinement share Python fence rendering and retain
their backend-specific prompts. The benchmark subprocess delegates model
parameter discovery and named or variadic kernel bindings to a separate
module, with the existing benchmark options and result schema.

The whole-tree comparison reports 707 exact definitions, down from 744 at
the start of this checkpoint. Deferred Blackwell sources remain in scope.

### Profiling reports, retries and timing

NCU and MCU share report serialization, atomic publication, version probing,
and semaphore release. Their version-field names, retry rules and artifact
names remain the same. Each NCU invocation captures a fresh CSV in a
temporary directory before publishing it, so a failed attempt cannot be
reported as a successful capture of the previous run. MCU uses its existing
cache policy and publishes a complete cache snapshot.

CUDA and MUSA now use one lazy bottleneck analyzer adapter. Each platform
keeps its dependency resolution order. The legacy CUDA benchmark and the
benchmark subprocess share Triton timing request assembly, retaining their
all-samples and three-window result conventions.

This checkpoint reduces the full-tree official comparison from 707 to 689
exact definitions and from 72 to 71 exact Python files.

### Diagnostic measurements and knowledge retrieval

The manager, orchestrator, and bottleneck analyzer share selection of flat or
per-kernel profiler measurements. They preserve the configured first-row or
generated-kernel preference. Roofline presentation and LLM prompts share the
same readings, and convergence history has its own state.

Bottleneck replies use a JSON container reader. Single-object replies keep
their nested causes, and mixed model output preserves valid entries. Nested
fix order and the legacy top-level fix fallback are retained.

The knowledge hierarchy and RAG context builder share breadth-first
traversal. Graph and embedding construction finish before replacement, so
a failed rebuild preserves the previous index. Fixed-input comparison
covered 72 diagnostic decisions and prompts and matched RAG ranking and
context rendering. The official function match count fell from 689 to 674.

### Subgraph references and candidate execution

Dispatch renders the reference separately from the backend instructions.
Convolution variants and pooling variants share argument assembly. The
reference text and parameter order match the previous dispatch implementation.

Single-file and bundle candidates use one attempt lifecycle, including
process selection, execution markers, a bounded stdout scan and validator
precedence. Bundle and single-file content preparation keep their respective
filename rules. Composition summaries derive their verification fields from
the shared result. Fenced composition replies have a dedicated reader that
preserves the last-Python-fence preference and canonical digests.

The previous snapshot matched 42 dispatch prompts, 14 reference results,
88 fenced responses, 100 canonicalization and digest cases, and 28
execution cases across both launchers and candidate formats. The full-tree
official comparison fell from 71 to 69 exact Python files and from 674 to
663 exact definitions. That checkpoint still included deferred Blackwell code.

### Search dispatch and compiled kernel identity

The beam shares one dispatch description between worker capacity and requests.
Actual requests still expand only the available parent entries in rank,
bottleneck, model and sample order. Beam and Greedy share the round limit,
and Greedy retains its plateau rule.

Compiled identity uses one numbering scheme for register and label
normalization. Cache hashing preserves filename framing and cache-relative
ordering. Beam retention uses this identity to keep the fastest measured
representative for each fingerprint. Unknown fingerprints remain independent.
The history and beam use the same measured runtime key.

The previous snapshot matched 648 dispatch snapshots, 138 normalized PTX
snippets, 26 cache digests, and 30 optimization rounds with their saved program
records and sampled inspirations. The official comparison fell from 69 to
68 exact Python files and from 663 to 652 exact definitions.

### Platform assembly, model requests, prompts and verification

The platform catalog owns the built-in roles. The registry expands shorthand
selections and filters construction context. CUDA and MUSA initial verification
share workspace staging and invocation. MUSA still uses the native bundle
configuration and its existing timeout.

OpenAI-compatible request formatting owns the per-model token budget and
reasoning options for both wire APIs. The chat paths share response handling and
record token usage once per API call. The provider registry keeps its configured
fallback order and validates preferred providers before starting a client.

Required and optional prompt templates use the same loader, including override
validation. The manager shares context rendering for generation, refinement and
optimization. A template reload publishes the new mapping after loading all
required templates.

Fusion, optimization and verification share native bundle writes. The legacy
verification runner has its own process module and writes replies to a temporary
file, so a large captured stream can finish within the existing timeout. The
regression fixture captures one million characters of stdout from a spawned test.

The fusion CLI, shape extraction and console share run workspace creation.
The command preserves its metadata format and exit codes. Against the official
baseline, the five groups reduced exact Python files from 68 to 65 and exact
definitions from 652 to 631.

### Argument binding, benchmark coordination and console reports

YAML defaults are applied through the callable's signature. Explicit
arguments take precedence and the binder preserves positional-only
parameters and variadic arguments. The class and function decorators use
the same call wrapper.

CUDA and MUSA use the same device-lock lifecycle for isolated measurements
and paired schedules. Reentry belongs to the current thread and a peer
thread waits for the device lock. The shared CUDA reference path keeps eager
and compiled timing rules. MUSA uses the existing bundle writer for both
single and paired measurements.

The optimization console discovers bundled inputs once per interface and
uses one strategy definition for selection and worker visibility. A report
module renders results and keeps generated source as literal text in HTML
previews. The generation console uses its own result presenter for the
existing success and failure text and artifact links.

The four groups reduced exact Python file matches from 51 to 49 and exact
definition matches from 275 to 254. An MTT S5000 rebuilt the saved native
MUSA ReLU, returned three positive timing windows, and completed the eager
reference measurement with the shared device lock released.

### Run logging and fusion state publication

Generation, optimization, verification and fusion attach log handlers to
each run or worker. Artifact log records keep their established logger
names. The optimization console receives its own live log stream while
the same records are written to the run's `manager.log`. Same-second
console runs and timestamped agent logs each claim a distinct path.

Fusion workers create their artifact directories through one workspace
description. Worker state, model replies, command metadata and the fusion
summary are published as complete JSON snapshots. An interrupted write
leaves the previous state available.

The official comparison fell from 49 to 48 exact Python file matches and
from 254 to 247 exact definitions.

### First residual review implementation

The NVIDIA catalog owns hardware lookup and console choices. Exact device
names, warning messages and defensive copies are preserved. Measured and
default Roofline results share one serialization method and preserve their
constructor signatures and field order. The baseline profile cache uses
the common projection of its four Roofline fields.

Provider clients are cached by their initialization settings. A changed
credential, endpoint or proxy creates a client for the current run. A forked
worker initializes its own client cache. Regression coverage uses fake
credentials and endpoints.

Three Triton example entry points share the generation and replay runner.
The original problem descriptions and saved output names are preserved.
Replaying a generated test uses its own temporary workspace and leaves
any existing caller files in place.

All five whole-file implementation candidates from the frozen review were
changed. The official comparison fell from 48 to 43 files and from 247 to
240 definitions. The frozen review records the 71 implementation
definitions still in its queue.

### Optimization records, knowledge retrieval and console sources

Saved optimization attempts and reflections use one record decoder.
Triton parameter scanning finds the first matching configuration and
keeps the existing block and launch parameter precedence. Reflection JSON
uses the shared container reader and can select a reply alongside
unrelated metadata. Local attempt evidence still supplies round and
performance fields.

The knowledge index owns the hierarchy, document vectors and precomputed
norms. Retrieval scores the same nodes in the same order, and a failed
index rebuild leaves the previous snapshot available.

Console problem sources use distinct files for same-millisecond submissions.
A selected descriptor is read directly so edits show on later selection.
Problem synthesis retains its prompt, model options and output shape.

The official audit fell from 240 to 227 exact definitions. All 13 came
from the prior implementation queue of 71. The frozen review records the
remaining 58 and retains the decisions for the 43 matching files.

### SDK initialization, platform assembly and runtime staging

OpenAI-compatible and Anthropic providers share API-key discovery, proxy
setup, SDK construction and readiness checks. Provider-specific options
preserve their defaults. Model lookup reflects the current model catalog.

The platform registry instantiates only missing roles when workers supply
explicit components. CUDA and MUSA initial verification use one adapter
for the workspace and case evidence, with their existing native options.
NCU profiling, MUSA benchmarking and verification stage the same runtime
support files. The NCU wrapper factory is created when first used.

Two sets of ReLU correctness checks passed on an MTT S5000, followed by
three native timing windows. The official comparison fell from 227 to 217
exact definitions and the implementation queue fell from 58 to 48.

### Fusion prompts, model readiness and optimization entry points

Shape extraction and composition use the same source-block renderer. The
shape schema and instructions live alongside their prompt assembly. Fixed
inputs preserve both shape messages and the wording rotation for CUDA,
MUSA and XPU, including whitespace and source text.

The router checks provider readiness once per distinct model in a proposed
configuration, then keeps the ready choices in their configured roles.
The optimization console reads newly captured text by offset and can still
return the full log. The optimization example uses the same invocation and
artifact paths for single-strategy runs and ordered comparisons.

The official comparison fell from 217 to 208 exact definitions and the
implementation queue fell from 48 to 39.

### Template catalog, search policies and initial measurement

The prompt catalog owns file selection, override loading, MUSA operator
variants and runtime templates. Explicit reload rereads disk, including
templates whose timestamps have been preserved. A failed load leaves the
previous compiled entries available.

Beam and Greedy initialize problem identity through the recorded search
base. Greedy uses one bottleneck plan for worker capacity and requests.
The optimization session uses the selected verifier and benchmarker
directly for initial, reference and historical-seed work. CUDA device
index discovery lives in the platform package and still avoids creating
a device context before worker startup.

The official comparison fell from 208 to 195 exact definitions and the
implementation queue fell from 39 to 26.

### Console jobs, knowledge graph and CUDA measurements

The fusion console resolves a selected or custom problem once per action.
Both comparison views receive the selected platform. The optimization
console delegates background execution, deadline handling and progress
updates to a stream that can be tested without a browser.

The knowledge graph loads its ordered descriptions, sample names and edge
tables as one graph before publication. Snapshot replay covers node text,
parent and child order, retrieval scores and example context.

The CUDA measurement adapter has its own module and keeps the existing
platform import. A fake benchmark engine verifies artifact paths, settings
and measurement evidence. The MUSA smoke check reuses the native ReLU bundle.

The official comparison fell from 195 to 189 exact definitions and the
implementation queue fell from 26 to 20.

### Provider readiness, generation cleanup and profile output

The base provider accepts constructed clients from SDK adapters. Relay
shares payload submission between single and batch calls and retries an
unreachable endpoint after a cooldown. Model selection uses one readiness
check for each provider attempt.

Generation closes the private agent and worker-manager log streams when a
run is cleaned up. The generation console performs cleanup on successful
and failed runs. Reusing an agent can reopen its append-mode log streams.

The shared profiler report and MUSA cache use one JSON encoder. Bottleneck
analysis initializes its local roofline analyzer only when needed.

The official comparison fell from 189 to 180 exact definitions. Eight
queued definitions changed, leaving 12. The protected provider initialization
hook also changed with the shared initialization contract.

### Candidate execution and residual implementation review

Fusion shares completion markers and process-group signaling between its
two candidate execution modes. Both use the same staged network guard
source. The multiprocessing child reconnects Python output streams when
the host has replaced them, so the existing verdict scan receives the
candidate's output. Generated-kernel compute checks retain their matching
order and backend-specific behavior in a dedicated module.

The generation console ignores deselection events. Fusion console output
masks the configured provider credentials as well as the existing labels.

The official comparison fell from 180 to 174 exact definitions. Six
queued implementations changed. The residual review retains five
compatibility methods and defers the CUDA cache preconditioning change
until it can be measured on hardware. See the [implementation decisions](exact-match-review.md#eighth-implementation-checkpoint).

### Legacy search exports and dry-run behavior

The compatibility record, mutator and sampler share one module. The
old import paths and serialized record fields are supported. BestSampler
can also read the highest-ranked entry from the current program store.

Dry-run optimization builds worker results from the selected parent and
its recorded time. Device defaults and the per-instance no-op roofline
analyzer are shared by the adapter's normal operations. The audit fell
from 43 to 40 matching Python files and from 174 to 164 exact definitions.
The [current residual audit](exact-match-review.md#current-residual-audit)
records the remaining file, definition and near-match counts.

### Route requests and console inspection

Model advice has explicit message and reply contracts. The compile preview
shares convolution metadata and shape probes across convolution variants.
Model CLI and UI use the same provider labels and model catalog. Built-in
provider labels require no client construction before availability checks.

The three audited rows moved below the 0.85 review threshold. Full-tree
exact counts remain at 40 Python files and 164 definitions. The
[remaining implementation priorities](exact-match-review.md#remaining-implementation-priorities)
group near matches by module and list the evidence required before changes.

### Optimization worker and round state

Worker setup binds the run's components and budgets once per invocation.
Independent measurements keep the current candidate, runtime leader and
utilization leader distinct. Candidate and baseline profiling share
source staging and the roofline cache fields. Failed verification records
a local reflection without contacting the model provider.

Seven fixed replays cover stable adoption, noise rejection, correctness
failure, cached profiling, unavailable profiling, early termination and
native MUSA packing. The audited comparison fell from 90 to 85 near
matches. Exact counts remain at 40 Python files and 164 definitions.

### Exact matches in active interfaces and adapters

Fusion CLI exit mapping, model provider ordering and search failure
reporting are owned by the contracts used at the call sites. The platform
registry constructs its role index from the shared factory catalog.
The dry-run backend shares logging for skipped verification, profiling
and diagnosis stages.

Exact Python matches fell from 40 to 37 files and from 164 to 157
definitions. The [current residual audit](exact-match-review.md#current-residual-audit)
records the remaining package, data, interface and hardware decisions.

### Device catalog and history lookups

NVIDIA device metadata ships as an attributed JSON resource. An installed
wheel loads all nine entries through the existing catalog interface.
History lookup, scope filtering and runtime ranking use shared query
logic. Existing JSON snapshots and tie ordering replay unchanged.

The source repair tests use the active compatibility function and verify
idempotence. Exact Python matches fell from 37 to 34 files and from 157
to 150 definitions. The definition change covers one history method and
six test wrappers. The source data and original device test cases remain
available for comparison.

### Optimization technique references and platform fixtures

The four optimization technique texts now share an attributed package
resource. The graph reads that catalog, and the old Python imports expose
the same text. The platform contract tests group device fields, guidance
and invalid names by behavior, with MUSA included in the same checks.

Exact matches fell from 34 to 30 Python files and from 150 to 129 definitions.
The definition decrease comes from test wrappers. The benchmark kernels
and the reference text used in prompts retain their existing contents.

### Baseline measurements, result output and knowledge graph edges

The optimization baseline resolves the known or measured kernel time,
cached or live SOL, and PyTorch reference separately. The measurements
used by the result record also render the optimization summary. Nine
fixed runs cover the original baseline paths and compare logs, calls,
metrics and artifact bytes.

History compatibility exports are resolved when requested. Knowledge graph
edge batches preserve input order and update forward and reverse edges
consistently. The bundled graph and retrieval contexts replay unchanged.
Exact matches fell from 30 to 29 Python files and from 129 to 127
definitions. The near-match list went from 84 to 83 rows.

### Fusion route results, verification jobs and platform diagnostics

Both fusion routes convert backend exceptions through a shared result
contract. Generation still cleans up its agent and composition still
loads the produced artifact. Verification launches a spawn-safe job and
keeps temporary workspaces alive through worker shutdown. The diagnosis
adapters lazily initialize the engines, and the retriever preserves the
highest-score selection and index order when scores tie.

Nine optimization path replays and fixtures for route outcomes, roofline
decisions and retrieval scores matched the previous snapshot. The focused
suite passed 219 tests. A native MUSA worker rebuilt the saved ReLU
bundle and passed the case suite plus six independent inputs. The near-match
list fell from 83 to 79 rows against `e064717`. The exact inventory remains
at 29 Python files and 127 upstream definitions.

### Fusion command options, benchmark execution and candidate handoff

The fusion CLI, router and stage commands share argument registration.
Help text, selected backend, budgets and error status replayed against the
previous snapshot. The direct benchmark script reuses a bound invocation
for candidate preview and timing. Six single-case, explicit-suite and
failure scenarios reproduced their output and JSON records.

Optimization saves the same prompt and reply through the candidate stage,
calls the same verifier and saves refinement and reflection records.
Nine optimization paths replayed with matching call order, source, result
fields and artifacts. Against `e064717`, the number of changed definitions
with similarity at least 0.85 went from 79 to 69.

### Platform loading, benchmark report ownership and fusion worker setup

Built-in factories and public platform exports share one catalog.
Listing roles and implementations does not load accelerator modules.
The optimization worker now prepares its directories and resolves device
specifications in separate steps with the same initialization order.

Each benchmark subprocess writes to a private report path. The caller
publishes that report at the established artifact path and handles
missing reports without reading measurements from a prior invocation.
Fusion workers reuse prompt preparation while reading the problem file
on each attempt and constructing fresh provider options per request.

The previous checkpoint matched 48 prompt combinations, a two-attempt
fusion run, platform exports and factory identities, worker initialization,
and four benchmark outcomes. Nine optimization paths also matched.
The exact Python file count went from 29 to 28. The changed definitions
with similarity at least 0.85 went from 69 to 65.

### Refinement feedback, fusion transport and recorded search

The generation and optimization APIs share bounded test feedback and candidate
validation. Sixteen fixed verification outcomes reproduced the call order,
recovery behavior, recorded output and terminal results. The dispatch renderer
preserved twelve subgraph prompts across CUDA, MUSA and XPU settings.
Fusion Responses uses the configured provider client when one is available,
including its endpoint and retry settings.

Search record and progress displays use the same latency formatter.
Beam and Greedy apply their stop conditions through the recorded strategy.
A 480-round search replay and nine optimization paths matched the previous
checkpoint. The exact definition count went from 127 to 125. Three changed
definitions left the 0.85 near-match inventory and the former exact program
representation entered it, for a reduction from 65 to 63 rows.

### Package entry points and shared verification fixtures

Seven empty markers became namespace packages. Seven implementation
packages now resolve existing re-exports only when accessed. The source
distribution and wheel built successfully. Loading from the unpacked wheel
verified public export identity, namespace imports, template availability,
and the fusion extraction command.

MatVec, RMSNorm and MaxPool3D share a staged correctness checker. Candidate
binding, in-place output, comparison and failure output matched in seven
CPU fixtures. The CUDA kernels and reference models retain their source
and hardware test requirements. Configuration injection scenarios use
parameterized assertions for direct, YAML, partial and variadic input.

The official exact inventory fell from 28 to 11 Python files and from
125 to 98 upstream definitions. The focused suite passed 261 tests.
Nine optimization paths and 480 search rounds replayed against the previous
snapshot, and the native MUSA ReLU passed the case suite and six independent
inputs.

### Benchmark input sizing and launch wrappers

The MatVec and MaxPool3D host wrappers calculate output dimensions and
launch grids directly. Fourteen fixed launch and validation scenarios
matched argument order, shapes, strides, dtypes, tile sizes and errors.
RMSNorm preserved return values and keyword consumption in 24 argument
patterns. All three device kernel bodies matched the previous snapshot.

MatVec accepts `MATVEC_M` and `MATVEC_K` overrides. MaxPool3D accepts
`MAXPOOL_BATCH_SIZE`, `MAXPOOL_CHANNELS`, `MAXPOOL_DEPTH`,
`MAXPOOL_HEIGHT` and `MAXPOOL_WIDTH`. Seeded CPU reference runs at smaller
sizes reproduced their inputs and outputs with the original defaults
checked separately. The CUDA launch comparisons use recorded calls.

The official exact inventory fell from 11 to seven Python files and
from 98 to 90 upstream definitions.

### Composition, provider selection and diagnostic prompts

The Triton and MUSA composers share request execution, attempt numbering
and artifact publication. Replay covered seven composition outcomes,
including malformed replies, retries and verification failures. A zero
attempt budget now raises a validation error before work begins. The MUSA
composer recovered from a malformed fixed reply and verified a native ReLU.

Console paths share provider identity, key hints and model choice handling.
Fixed cases matched the original dropdown policy and eight pipeline UI
outcomes. Five diagnosis cases and nine optimization paths replayed with
the same prompts, results and artifacts. The regression suite passed
250 tests.

The official exact definition inventory fell from 90 to 83. Definitions
at or above 0.85 similarity fell from 63 to 53, including 48 in production
code. The seven retained upstream examples remain in the audit.

### Worker inputs, timing and verification records

Verification reads worker options when creating jobs, so later updates to manager
settings still reach each worker. Optimization passes a named job to the child
with the per-device lock and arguments to the existing candidate evaluation.
The child still stages `problem.py`, runs one optimization round and publishes
the existing success or error payload. Temporary verification log directories
now use the prefix `kernel_verification_logs_`.

CUDA timing shares warmup and repeat defaults between launcher and subprocess.
NCU takes shared runtime settings and renders both source module paths through
the same validation. Verification publishes each round's JSON atomically before
appending it to in-memory history. Attempt and reflection prompts use shared
field and runtime formatting. Dry-run messages use the same formatting as
verification, timing, profiling and diagnosis skips.

The exact definition count fell from 83 to 82, and changed definitions with
normalized token similarity of at least 0.85 fell from 53 to 43. The seven CUDA
knowledge examples remain byte-for-byte identical.

### Search contracts, storage and backend capabilities

Search policies, the session, and worker dispatch now use the same candidate
and worker outcome shapes. Greedy and Beam inherit common initialization and
failure handling while retaining their selection, feedback and stop rules.
The search store shares ranking and sampling with its storage interface.
History and the fusion routing cache share atomic JSON publication.

Platform ports specify which data moves between profiling, diagnosis, retrieval
and worker dispatch. Stateless roofline analyzers use the default reset.
Backends can omit compiled reference timing and return the existing unavailable
sentinel. Providers that only support one request can use independent requests
as their multi-sample default. The OpenAI Responses path reuses the same
loop, and native batching still uses the provider's own request. Device and
kernel backend choices share the configuration lookup and failure formatting.

The exact inventory fell from 82 to 58 definitions. At the 0.85 similarity
threshold, changed definitions rose from 43 to 51, including interface
declarations that moved from exact to high similarity. The two categories
combined fell from 125 to 109 definitions. All seven retained knowledge
examples match byte for byte.

### Exact residual definitions

Search policies share the round limit and the ranked sampling fallback. Search
history uses the same index insertion path for live entries and entries decoded
from disk. SDK provider availability reuses the base client's readiness check.
Required search, benchmark, and provider methods report a missing implementation
instead of returning an implicit value when called through a base method.

Measured and dry-run roofline analyzers share the missing-data result and stop
decision. Roofline, gate, smoke, baseline, productivity, and operator-signature
records share one serializer. The existing script entry points still run from a
source checkout.

PyTorch reference edits remove redundant parameterless constructors, share
RMSNorm feature and input shape configuration, and describe the valid MaxPool3d
arguments and index outputs. The reference configuration and numerical outputs
match the previous checkpoint. This pass retains all existing file paths.

The exact inventory fell from 58 to 35 definitions. Seven retained knowledge
examples account for 22 rows. Three CUDA-targeted benchmark kernels and the L2
cache helper account for four. The remaining nine come from reference functions,
history and search interfaces, and knowledge-graph accessors.

### Exact closeout and fusion, diagnosis, and worker consolidation

The exact inventory is closed at 35 definitions. The seven retained Triton
knowledge samples match upstream by SHA-256. The remaining rows represent four
CUDA validation items, three benchmark reference methods and six compatibility
methods.

Automatic routing and subgraph dispatch use the same generation session for
source-target arguments and cleanup. Each entry point supplies its existing
timeout and its own error policy. Pipeline and automatic routing use the same
pipeline settings to carry the model and stage limits. The standalone
diagnoser and backend adapters share prompt construction, provider requests,
debug artifact publication and response decoding. Roofline construction stays
lazy at the platform boundary.

Worker startup shares launch options and problem-source staging. The manager
selects the launch target before allocating per-device locks. Choosing the
built-in MUSA runner by name therefore uses spawn for both the locks and the
processes, including when target_platform is omitted. Custom registrations
without a fixed worker platform continue to use the requested target.

Against the same upstream revision the high-similarity definition count fell
from 58 to 53, including a reduction from 51 to 46 in the implementation packages.

### Benchmark, source catalog, and retrieval boundaries

The CUDA manager and candidate workers construct their benchmark engine through
the same factory. The Triton benchmark subprocess uses the shared timing
defaults and preserves the existing CLI flags and help.

Fusion preview, dispatch, worker-count selection and composition read the same
subgraph artifact format. Each entry point retains its existing error response.
Console problem selection shares KernelBench discovery and optional source
reads while retaining display labels and ordering. A retrieved RAG node uses
the same context renderer from both the standalone and platform entry points.
Platform context rendering can use a supplied node without loading the embedding
index. The dry-run prescriber inherits the empty retrieval result.

Compared with the preceding checkpoint, high-similarity definitions fell from
53 to 48. The 35 exact definition matches remain in the closed inventory.
All seven retained Triton knowledge files have their upstream SHA-256 values.

### Provider setup, Beam expansion, and console output

OpenAI and Grok share endpoint and credential initialization through the SDK
base. Completion limits retain the existing model policy and use a configurable
provider default. Regenerate request payloads in a fixture to check both API
modes and the reasoning and output-limit settings.

Beam expansion now owns the settings used to filter strategy input, compute
worker capacity and enumerate candidates. Candidate ordering, model snapshots and
sample counts follow the existing defaults and overrides. The prompt catalog
handles named lookups and rendering for test, guideline and custom prompts.

The fusion and pipeline consoles share the output field order and download-path
conversion. Manager and worker logs use the same incremental read operation.
The manager capture returns the number of characters written, as expected from
a text stream.

The high-similarity inventory fell from 48 to 42 definitions, including a
reduction from 41 to 35 in the implementation packages. The 35 exact matches
remain in the closed inventory and the seven retained knowledge files match by
SHA-256.

### Component lookup, Roofline defaults, and search history

The platform registry shares role lookups and sorted names across factory
selection and diagnostics. The worker-platform query reads fixed platform
metadata before loading a component or expanding a family across all roles.

Roofline construction uses the same settings for platform adapters and diagnosis
fallbacks. The platform adapter still constructs its analyzer on first use.
Backends without measurements share the unmeasured result and a configurable
stop reason. The dry-run backend keeps its existing stop reason, and the
generic fallback continues when there is no reason to stop.

The JSON history store directly reuses the ordered program index. Reads, writes
and decoded snapshots share program identifiers and insertion semantics. The
`programs` setter still replaces the records seen by subsequent queries.
The file format and stable ranking for tied timings are preserved.

The high-similarity inventory fell from 42 to 38 definitions. The 35 exact
matches remain in the closed inventory, including the 22 definitions from
the seven retained Triton knowledge samples.

### Independent requests, warmup, and optional diagnosis

Independent provider requests share one loop for fixed or per-sample options.
Anthropic retains its existing temperature increment. Relay payload construction
owns the requested sample count and preserves the existing reasoning options
and payload fields.

Event, Inductor, and compiled-reference measurements share the same warmup
operation. Each path retains its synchronization points. Triton and Inductor
use the published timing defaults. Both the NVIDIA platform adapter and
candidate-worker fallback use one NCU factory to prepare the artifact
directory and pass the runtime options. The platform adapter still constructs
its profiler on demand.

The base diagnostic adapter supplies an empty result and an unmeasured Roofline
when no diagnostic model is configured. The dry-run specialization logs the
skipped diagnosis and uses its existing stop policy. Configured analyzers still
use the model-driven diagnosis workflow.

The high-similarity count fell from 38 to 34 definitions, with a reduction
from 31 to 27 in the implementation packages. The 35 exact rows remain in the
closed inventory.

### Fusion configuration, diagnosis inputs, and history replay

The fusion console and extraction stage use one winner-run configuration
factory. The console passes its reasoning toggle, and extraction uses the
factory default. The console assembles the run and comparison results on
the UI controller, where both calls share the selected problem path. The
button keeps its input and output order.

Standalone and platform diagnostics bind model options and prompt limits
through the same request constructor. Standalone analysis reads mutable
options when each request starts. Platform diagnostics continue to resolve
and cache provider dependencies on first use.

The ordered program index stages the full decoded history before merging.
Existing keys retain their positions, repeated keys take the last record,
and a decode failure leaves the index intact.

The audit reports 32 high-similarity rows, down from 34, including 25
implementation rows, down from 27. The closed inventory contains 35 exact
definitions and seven byte-identical Triton knowledge samples.

### Shared Roofline session and component registry

The Roofline interface owns the optional analysis session and its lifecycle.
The measured adapter supplies the factory and constructs the analyzer at the
first sample or stop query. Reset before first use leaves the analyzer
uninitialized. The fallback still returns a fresh unmeasured result and
uses the backend's stop policy.

The registry uses one index keyed by role and implementation. Registration,
existence checks, factory resolution, and worker launch target selection use
the same keys. Component lists and factory lookup errors retain sorted
choices. Listing and checking registrations leave import and construction
to the factory lookup.

The high-similarity count fell from 32 to 27, including a reduction from
25 to 20 implementation rows. The closed exact-match inventory still
contains 35 definitions and seven byte-identical Triton knowledge samples.

### Native bundle inputs, source previews, and knowledge edges

The native MUSA bundle has one ordered source-file manifest. Backend
requirements, model-output filename normalization, example loading, benchmark
checks, and profiler cache-key calculation use that manifest. Example reports
use shared heading and bundle-output routines while retaining their text,
paths, and result JSON shape.

Console source previews use one UTF-8 reader. Callers either display the
preserved I/O error or use an empty preview. Invalid UTF-8 keeps its existing
error behavior.

The knowledge graph stages each adjacency batch before appending it. Both
directions preserve insertion order and duplicate references, and an iterator
that fails partway leaves the adjacency unchanged.

The high-similarity count fell from 27 to 23, including a reduction from
20 to 17 implementation rows. The closed exact-match inventory contains
35 definitions and seven byte-identical Triton knowledge samples.

### NCU execution and search history records

The NVIDIA registry component uses the same profiling implementation as
the candidate-worker fallback. The profiler owns artifact-directory
preparation. The registry path prepares it on first use, and the
candidate-worker factory prepares it during setup. Both retain their
configured logger, NCU binary, timeout, and profiling semaphore.

Search history uses one factory for both fresh and reverified starting
programs. Result rows and diagnostic representations use the record's
runtime and preserve their existing field order and precision.

The high-similarity count fell from 23 to 21, including a reduction from
17 to 15 implementation rows. The closed exact-match inventory contains
35 definitions and seven byte-identical Triton knowledge samples.

### Device selection, indexed queries, and Roofline defaults

Fusion configurations and the optimization worker resolve the current
target name through the same platform configuration class. The lookup stays
on demand and keeps the existing accepted names and error messages.

The in-memory program index owns lookups, enumeration, counting, and
inspiration sampling. The JSON store adds atomic persistence and keeps
the existing `programs` view. Empty problem IDs retain their filtering
behavior for each query.

Roofline settings resolve the logger and configuration when the analysis
session begins. Caller-provided instances remain in use, and every
default analyzer receives an independent configuration and history.

The high-similarity count fell from 21 to 20, including a reduction from
15 to 14 implementation rows. The closed exact-match inventory contains
35 definitions and seven byte-identical Triton knowledge samples.

### Residual review closeout

The optimization console assembles log lines across polls, with separate
buffers for the manager and each worker log file. It flushes unfinished
lines when a run completes and preserves the capture stream's write count
and raw text. The regression covers fragmented manager and worker messages.

The RMSNorm host wrapper validates arguments and passes the tensor shape
and strides to a dedicated launch routine. The compiled kernel stays
intact. An MTT S5000 replay covers in-place and out-of-place results,
strides, multiple widths, and two dtypes.

The tests verify public export identity, YAML value types, and availability
of each routing model once per configuration. All 20 pending upstream rows
have been reviewed. Four fell below the high-similarity threshold. The
other 16 have explicit retention decisions in the match review. The exact
inventory contains 35 definitions and seven byte-identical knowledge samples.

### Reassessment of exact and high-similarity matches

The RMSNorm kernel calculates lane addresses once and reuses them across
its two channel passes. The launch grid, masking, 64-bit strides, and
floating-point operations follow the same contract.

The MatVec reference uses the two-matrix operation for its benchmark path
and keeps general matrix multiplication for other ranks. MaxPool3d builds
its layer and publishes benchmark initialization inputs from the same
spatial argument record. The round budget centralizes iteration and the
inclusive stop boundary while preserving the existing search policy.

Four exact matches and two high-similarity matches left their inventories.
The current counts are 31 exact definitions, 14 high-similarity rows,
and seven byte-identical Triton knowledge samples.

### Target selection and package layout result

Generation, prompting, and fusion now use one backend compatibility check.
The three entry points retain their existing error messages and resolution
order. Generation and prompting also share the default platform lookup.

| Responsibility | Canonical module | Compatibility import |
| --- | --- | --- |
| Kernel source backend definitions and validation | `zjlab_agent.targets.backends` | `zjlab_agent.backend_registry` |
| Device configuration and defaults | `zjlab_agent.targets.devices` | `zjlab_agent.platform_config` |
| Native Torch device calls | `zjlab_agent.targets.torch_runtime` | `zjlab_agent.torch_platform` |
| Configuration choice lookup | `zjlab_agent.targets.options` | `zjlab_agent.config_options` |

Legacy imports reference the canonical module objects. The installed wheel
resolves the former module names used in pickled target configurations,
includes the existing templates and fusion resources, and declares the five
CLI entry points. UI entry imports use a Gradio stub on the validation host.

The audit normalizes the four relocations and covers 448 current paths,
including the compatibility imports and the new package. It reports
31 exact definition matches and 14 high-similarity rows. The seven Triton
knowledge files remain byte-identical.

### Prompt assembly and package layout result

Template selection and knowledge retrieval share the common MUSA operator
aliases. Knowledge retrieval retains its additional fallbacks for
`reduce` and `unknown`. It reads each eligible file once and tracks the
rendered length including headings and separators as it builds the output.

| Responsibility | Canonical module | Compatibility import |
| --- | --- | --- |
| Prompt construction and rendering | `zjlab_agent.prompts.manager` | `zjlab_agent.prompt_manager` |
| Static problem context and operator families | `zjlab_agent.prompts.context` | `zjlab_agent.prompt_context` |
| Backend template catalog | `zjlab_agent.prompts.catalog` | `zjlab_agent.prompt_templates` |
| MUSA knowledge retrieval | `zjlab_agent.prompts.knowledge` | `zjlab_agent.musa_knowledge` |

The bundled template and knowledge paths retain their locations in the
installed package. Legacy imports reference the new implementation module
objects. A fixed prompt replay covers CUDA, MUSA, and XPU targets, both
source backends, custom templates, reload behavior, and knowledge budgets.

The audit normalizes the four relocations. It covers 453 current paths
and reports 31 exact definitions and 14 high-similarity rows, including
the seven byte-identical knowledge sample files in the exact inventory.

### Contract and device definition review

The user authorized revised source text for the seven Triton knowledge
samples. Portable examples were validated on the MUSA device. A host and
kernel trace replays TMA descriptor shapes, offsets, launch grids, and
allocations. The original persistent add needs its unsupported loop hint
removed in the replay fixture to run on the installed MUSA Triton.

The history store shares one ID lookup and no-storage hook, and search
strategies share incumbent selection. Device resolution and provider
message contracts also have shared implementations. The cache sweep
retains the allocation volume, fill value, and ordering of operations.

There are zero identical Python files, one cross-file exact definition
match from the three empty benchmark constructor helpers, and zero
high-similarity changed definitions. The device validation host provides
MUSA coverage and a simulated TMA trace.

### Search, measurement, and knowledge layout result

The former optimization component and performance trees now place
implementations under their active responsibilities.

| Responsibility | Canonical locations |
| --- | --- |
| Search policies, history, and candidate execution | `optimization/search/policies`, `optimization/search/archive`, `optimization/execution` |
| Timed benchmarks, NCU collection, and counter reports | `measurement/benchmark`, `measurement/ncu`, `measurement/counters` |
| Diagnosis, metrics interpretation, and Roofline | `diagnostics/advice`, `diagnostics/signals`, `diagnostics/roofline` |
| Knowledge graph, Triton examples, and source references | `knowledge/graph`, `knowledge/triton_examples`, `knowledge/references` |

The prior optimization component and performance import roots dispatch to
these canonical modules. Old package imports and old `python -m` paths use
the relocated implementations. The benchmark subprocess and NCU wrapper
use their canonical file locations, and the knowledge graph locates all
seven examples through its resource helper. The audit records 73 moves
and covers 460 current paths.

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

## Generation and verification response parsing

```text
find fences marked for the requested language, otherwise find unmarked fences
if there are no fences, accept trimmed text with an existing code line prefix
when selecting among several candidates, prefer the first kernel entry point
if a kernel entry point was requested but absent, select the longest block
otherwise select the first block
```

Both existing entry points apply the shared parser and warn only for nonempty
responses with no code. Keep the reference input contract callable through
the generation agent while placing its implementation with generation code.

## Generation and verification modules

```text
generation pipeline
  prepare the correctness test and initial candidates using the current prompts
  for a native seed, check bundle files, wrapper and model binding in that order
  pass the seeds and test sources to the verification coordinator

verification coordinator
  create workspaces and start workers in seed order using one platform context
  select the first successful result from the run's result queue
  signal remaining workers, then stop and join them before removing workspaces
  discard the completed run's queue so a later run cannot see old results

verification worker
  validate the candidate and stage the kernel and test scripts in its workspace
  run the explicit companion first, then the other tests in existing order
  retain the current result fields, diagnostics and refinement policy
```

Keep the old import paths available and use the same implementation module
under either path. Keep existing prompt text, test filenames, seed order and
result fields. On partial startup failure, stop already started workers before
cleaning up their workspaces.

## Optimization session

```text
validate the initial program and measure the fresh reference baselines
retrieve relevant experience after verifying and tracing the reference
snapshot historical candidates before storing the current implementation
reverify and remeasure each historical candidate against the active parent
select only a candidate that passes the paired decision and is faster
run search rounds against the chosen starting point
  select candidates, run workers, record measurements, update the strategy
  stop at the existing improvement threshold or when no candidates remain
return the existing results, profiling data and retrieval attribution
```

Keep the CLI, public result fields, measurement order, historical decisions
and early-stop semantics. Use one implementation under old and new import paths.

## Fuser stage modules

```text
extract subgraphs into the requested run directory
for each subgraph, build the existing prompt and run a dedicated agent
  always clean up the agent
  validate the payload against the selected backend before writing files
publish the summary in input order and compose the kernel from that summary
```

Keep the existing CLI module names and summary schema. The compatibility modules
delegate to the stages without retaining a second implementation.

## Profiling metrics and optimization diagnostics

```text
keep device-specific collection separate from report interpretation
read NCU CSV rows or decode MCU table rows using the tool's report format
retain unit handling, duplicate names, kernel selection and metric order
map MUSA percentage metrics to the shared peak-utilization keys
compute roofline efficiency and stop decisions using the existing thresholds
render metric sections and prompt JSON with the existing field and row order
```

Use fixed report fixtures to compare parsed values, diagnostics and prompts.
The legacy profile and platform modules continue to expose their existing names.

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

## Backend-neutral package layout

```text
select a target device and source backend independently
generate candidates in generation and verify them in verification
load bundle files in artifacts and apply native source checks before compilation
search for improvements in optimization using metrics from performance
route, extract, dispatch and compose subgraphs in fusion when requested
```

The main import is `from zjlab_agent import KernelGenerationAgent`. Python
callers use the new package names and the fusion module commands use
`python -m zjlab_agent.fusion...`. The installed console command names remain
available. Historical design notes and copyright notices retain provenance.

## Fusion worker lifecycle and optional Oink registration

```text
serialize the worker configuration once and start workers in the selected device context
read the first passing result or stop when workers exit or cancellation arrives
join started workers and close per-run queues on every exit
package the selected code and its optional run logs before publishing the result

serialize Oink registration requests and share the device/dependency check
install the requested custom ops or ATen overrides once after a successful check
capture both native ATen fallbacks before installing overrides
preserve native forward/backward shapes and masked outputs
```

## Routing analysis and benchmark timing

```text
collect static routing features in source traversal order
choose a cached or model-supplied route, then fall back to the static policy
use one ordered dispatcher for both route directions
resolve benchmark exports and prepare device inputs once
measure fixed event windows with the actual runtime and keep the original sampling policy
```
