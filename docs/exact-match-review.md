# Exact-match review at the run-log checkpoint

This review freezes the pre-change inventory for official KernelAgent
revision `e064717`. It covers 48 Python files and 247 definitions. See the
[refactor plan](deep-clean-design.md#residual-match-review) for the process.
The TSV inventories retain source lines, digests and the upstream paths.

A file can contain retained interfaces and a method that is scheduled for
refactoring. File and definition counts are evaluated independently.

| Decision | Files | Functions and methods |
| --- | ---: | ---: |
| Refactor implementation | 5 | 80 |
| Retain interface | 2 | 42 |
| Retain data or package surface | 23 | 0 |
| Retain regression or reference | 6 | 77 |
| Validate on hardware before rewriting | 9 | 31 |
| Retain compatibility pending review | 3 | 17 |

## First implementation checkpoint

All five files selected for work were changed. The GPU hardware values and
the three demo prompts were preserved. The old GPU module remains a compatible
import and command entry point. The three examples share a runner and replay
the generated test in a temporary directory.

Seven definitions left the exact-match inventory. There are 43 matching files
and 240 matching definitions in the new audit. Two upstream Roofline
serialization definitions map to a single retained serializer. The initial
queue of 80 definitions now has 71 remaining after those decisions.

## Second implementation checkpoint

Optimization attempts and reflections share a decoder for saved records.
Triton tuning parameters have their own scanner. Knowledge retrieval
publishes a complete index and keeps the embedding norms needed for scoring.
Pipeline and generation consoles share source preparation.

Thirteen definitions from the implementation queue left the exact-match
inventory, leaving 58 queued definitions and 227 total matching definitions.
The 43 matching files retain their original review decisions.

## Third implementation checkpoint

OpenAI-compatible and Anthropic adapters share authenticated client setup.
Worker platform resolution skips factories for explicitly supplied components.
CUDA and MUSA share initial verifier setup. Profiling, benchmarking and
verification use one runtime staging path for their isolated scripts.

Ten definitions from the implementation queue left the exact-match inventory.
The audit now reports 217 matching definitions, 48 queued implementation
definitions and 43 matching files with recorded review decisions.

## Fourth implementation checkpoint

Fusion shape extraction and composition share source-block rendering.
Model readiness is checked once per distinct model in a proposed route.
The optimization example shares strategy invocation, and the console
reads the captured stream incrementally.

Nine definitions left the implementation queue. They cover the shape
prompt, wording selection, model validation, two example strategy
definitions and four log stream methods. The official comparison reports
208 exact definitions, including 39 queued implementation definitions.
The 43 matching files retain their original review decisions.

## Fifth implementation checkpoint

The template catalog owns loading and updates. Beam and Greedy share
problem initialization; one Greedy dispatch plan sets the worker count
and candidate requests. The optimization session calls the selected
verification and timing components directly. CUDA discovery lives in the
platform package.

Thirteen definitions left the implementation queue. The official
comparison reports 195 exact definitions, including 26 still queued.
The 43 matching files retain their original review decisions.

## Sixth implementation checkpoint

The fusion console uses one problem selection and forwards the selected
platform to extraction. The optimization console uses a dedicated worker
stream. The optimization knowledge graph reads from ordered layout tables,
and the CUDA benchmark adapter lives in its own module.

Six definitions left the implementation queue. The official comparison
reports 189 exact definitions, including 20 still queued. The 43 matching
files retain their original review decisions.

## Seventh implementation checkpoint

Provider initialization, model catalog access and Relay recovery were
updated. Generation cleanup closes its file streams. The profiler and MUSA
cache share JSON encoding, and the bottleneck analyzer defers creating a
local roofline analyzer until needed.

Eight queued definitions and the protected provider initialization hook
left the exact-match list. The official comparison reports 180 exact
definitions, including 12 still queued, and 43 matching Python files.

## Eighth implementation checkpoint

Six definitions left the exact-match list. They cover candidate launch
and process-group cleanup, network guard staging, generation console
selection, credential masking and the generated-kernel compute scan. The
official comparison reports 174 exact definitions and 43 matching Python
files.

The six definitions left from the frozen implementation queue have these
decisions. Five interface methods stay available. One CUDA timing helper
still needs hardware verification before replacement.

| Definition | Decision | Reason |
| --- | --- | --- |
| `OptNode.add_children`, `OptNode.add_parents` | Retain interface | Callers can extend either public adjacency list with the existing insertion order and multiplicity. |
| `OptNode.__repr__` | Retain interface | Preserve the diagnostic representation and graph identity behavior. |
| `OptHierarchy.get_root` | Retain interface | Existing retrieval and external callers can still access the root of the loaded graph. |
| `GreedyStrategy.get_best_program` | Retain interface | Preserve the search contract, including the empty state before initialization. |
| `clear_l2_cache` | Validate on hardware before rewriting | CUDA cache preconditioning can shift measured distributions and change candidate rankings. Compare timings on the same CUDA hardware before replacing it. |

## Current residual audit

The 67-baseline audit covers 460 current files and 1,099 upstream definitions.
It reports zero exact Python file matches, one exact definition match,
and zero definitions at or above 0.85 among changed matches.

The audit links the former optimization component and performance trees
to the current search, execution, measurement, diagnostics, and knowledge
modules. Their legacy import roots resolve to the relocated code.

The one exact row comes from the repository-wide search for equivalent
syntax. The current MatVec `get_init_inputs` reads its workload descriptor.
The official empty-list implementation matches the independently shipped
Sigmoid, SiLU, and ReLU reference methods that take no constructor arguments.
The TSV records those equivalent definitions alongside the origin.

All previously matching production definitions were changed, including the
seven Triton samples after receiving explicit approval. The ordinary and
persistent add samples share tile-offset calculations within each example.
The plain and swizzled matrix multiplications share their row, column, and
reduction coordinates during each launch. The TMA samples reuse their
descriptor offsets and build their launch grids in the host wrappers.

The MatVec and MaxPool3d JIT kernels were exercised directly on MUSA.
The three NVIDIA TMA examples were compared through descriptor, allocation,
grid, and tile-coordinate traces. Their CUDA compilation and timing require
suitable NVIDIA hardware.

Seven packages use namespace discovery in place of empty markers. Seven
optimization packages preserve their exported names through deferred imports.
The former whole-file matches [records](../zjlab_agent/optimization/components/searching/history/records.py),
[mutator](../zjlab_agent/optimization/components/searching/mutation/mutator.py)
and [sampler](../zjlab_agent/optimization/components/searching/sampling/sampler.py)
now expose compatibility imports for one implementation. The old record
format, prompt output and store calls replay against the checkpoint.
The search record representation now shares latency formatting with progress
logs. Beam and Greedy share stop evaluation. `ProgramEntry.__repr__`,
`AttemptRecord.__repr__` and the original Beam round-limit definition have left
the exact inventory.
The [noop backend](../zjlab_agent/platform/noop.py) now uses a single
worker-result builder and static device defaults. The benchmark example
still traverses the normal optimization entry point. The dry-run roofline uses the same missing-measurement result
and stop-decision representation as the measured backend.

The route model request, torch.compile preview and model inventory were
refactored. The original routes, prompt bytes and console outputs were
replayed with fixed inputs. The preview also handles a model that exposes
`group_norm` without a second `gn` attribute.

The optimization worker now assembles run configuration separately. A
round keeps measured runtime and utilization champions in distinct
records, while the candidate and baseline profilers share source staging.
Verification failures generate a local reflection. The provider path
retains the original prompt, token limit and response artifact. Seven
round replays compare call order, selected and refined source, timings,
reflection fields and saved artifacts, including one MUSA bundle scenario.

Fusion CLI exit decisions, model provider selection and worker failure
logging now live with their respective contracts. Their three files
left the file-level exact inventory. Platform registration loads a
single catalog, and three dry-run methods share stage logging.

The NVIDIA device catalog now reads an attributed package resource with
all nine original entries. The history store shares an index for key
lookup, scope filtering and timing order. Fixed history snapshots and 30
query sets replay identically. The device compatibility test matrix calls
the live source repair function, retains the six original scenarios and
covers MUSA and repeat application. Two production files and one test
file left the exact inventory. The seven definition rows cover one history
method and six former test wrappers.

Four technique references now load from one attributed package resource.
The compatibility modules expose the original text, and the graph loads
the catalog without importing those modules. The graph and retrieval
replays retain exact text and sample order. The consolidated platform
matrix exercises the registered device names, defaults, CUDA and XPU
guidance, MUSA guidance, repair settings and invalid input errors. Four
production Python modules and 21 test definition rows left exact matching.

Optimization baseline collection uses separate kernel, cached SOL and
reference steps. The runtime and utilization measurements feed the same
result metrics and console report. Nine fixed runs replay the call
order, logs, result keys and files. The history package loads legacy
attempt exports on request. Knowledge graph wiring takes an ordered
snapshot of the edges before updating both sides, including when the
input iterable aliases a node's existing child list.

The fusion router shares backend failure conversion and keeps each route's
result fields. Verification workers take named job inputs and release
their temporary directories after the processes have stopped. Platform
diagnostics initialize their analyzers on demand. Knowledge retrieval
selects the best score while retaining score order and first-match ties.

Fusion commands share budget and backend argument definitions. The benchmark
subprocess owns separate single-case and case-suite flows. A single prepared
invocation supplies both its untimed preview and the timing windows.
Optimization sends candidate requests and checks in a dedicated module.
Reflection records use the same attempt metadata across success and failure.

The platform package now resolves built-in implementations from a shared
catalog on demand. Its public exports keep their original names and order,
and its initializer left the exact-match inventory. The benchmark caller
stages subprocess reports privately before publishing them. Fusion workers
share prompt preparation across retries and derive their settings from the
orchestrator configuration.

Generation and optimization now share refinement feedback and candidate
validation while preserving their respective recovery behavior. Fusion
dispatch uses a dedicated problem renderer, and Responses streaming uses
the provider's client when available.

Three CUDA examples share the same reference checker. It is staged with
their verification scripts and uses the same model parameter extraction
as the benchmark caller. Configuration injection uses a matrix of callable
and constructor scenarios. Those changes removed 27 exact definition rows.

The MatVec and MaxPool3D examples build their launch grids directly from
the chosen tile dimensions. Their reference inputs support smaller sizes
through environment variables while retaining the original defaults.
RMSNorm resolves output aliases in order and preserves the existing
positional and keyword calling patterns.

Fusion composition shares the attempt loop, input loading and summary
publication. Its two backends keep their own prompt and verification
behavior. Console selection reads the built-in provider profiles without
constructing clients. Diagnosis and optimization prompts share the focused
bottleneck fields and the utilization sample is parsed once.

Search and dispatch share request and outcome formats. Lookup and sampling
logic can be reused by other stores. Eight revised interface declarations
and one inherited dry-run reset are still within the high-similarity range.

## High-similarity reassessment

All 14 previous high-similarity rows fell below 0.85. Device selection
shares one lookup for names and configuration objects. History lookup,
selection, and volatile persistence share their implementations. Platform
and provider contracts preserve their method names and arguments, with
explicit errors for unimplemented operations. The logging stream appends
independently of its read cursor. The audit maps the former definitions
to their current implementations and retains the single exact syntactic
coincidence described above.

## Python files at the run-log checkpoint

| Current path | Match | Decision | Reason |
| --- | --- | --- | --- |
| `examples/optimize_01_matvec/input.py` | `byte_equal` | Validate on hardware before rewriting | Kernel source or prompt example with device-specific correctness and timing. |
| `examples/optimize_01_matvec/problem.py` | `byte_equal` | Retain regression or reference | Benchmark problem, correctness reference or regression cases. |
| `examples/optimize_01_matvec/test.py` | `byte_equal` | Retain regression or reference | Benchmark problem, correctness reference or regression cases. |
| `examples/optimize_02_rmsnorm/test.py` | `byte_equal` | Retain regression or reference | Benchmark problem, correctness reference or regression cases. |
| `examples/optimize_03_max_pooling/input.py` | `byte_equal` | Validate on hardware before rewriting | Kernel source or prompt example with device-specific correctness and timing. |
| `examples/optimize_03_max_pooling/problem.py` | `byte_equal` | Retain regression or reference | Benchmark problem, correctness reference or regression cases. |
| `examples/optimize_03_max_pooling/test.py` | `byte_equal` | Retain regression or reference | Benchmark problem, correctness reference or regression cases. |
| `examples/triton_01_element_add.py` | `ast_equal` | Refactor implementation | Consolidate demo entry-point plumbing with a mocked agent first. |
| `examples/triton_02_fused_reduction_gemm.py` | `ast_equal` | Refactor implementation | Consolidate demo entry-point plumbing with a mocked agent first. |
| `examples/triton_03_fused_dcpp.py` | `ast_equal` | Refactor implementation | Consolidate demo entry-point plumbing with a mocked agent first. |
| `tests/test_autopatch.py` | `ast_equal` | Retain regression or reference | Benchmark problem, correctness reference or regression cases. |
| `utils/providers/model_config.py` | `ast_equal` | Retain data or package surface | Configuration, measured device specifications or reference prompt text. |
| `zjlab_agent/fusion/__init__.py` | `byte_equal` | Retain data or package surface | Package marker or stable import surface. |
| `zjlab_agent/fusion/constants.py` | `byte_equal` | Retain data or package surface | Configuration, measured device specifications or reference prompt text. |
| `zjlab_agent/optimization/components/benchmarking/__init__.py` | `byte_equal` | Retain data or package surface | Package marker or stable import surface. |
| `zjlab_agent/optimization/components/orchestrator/__init__.py` | `byte_equal` | Retain data or package surface | Package marker or stable import surface. |
| `zjlab_agent/optimization/components/prescribing/__init__.py` | `byte_equal` | Retain data or package surface | Package marker or stable import surface. |
| `zjlab_agent/optimization/components/profiling/__init__.py` | `byte_equal` | Retain data or package surface | Package marker or stable import surface. |
| `zjlab_agent/optimization/components/searching/__init__.py` | `byte_equal` | Retain data or package surface | Package marker or stable import surface. |
| `zjlab_agent/optimization/components/searching/history/__init__.py` | `byte_equal` | Retain data or package surface | Package marker or stable import surface. |
| `zjlab_agent/optimization/components/searching/history/records.py` | `byte_equal` | Retain compatibility pending review | Exported legacy search surface. The active Beam/Greedy workflow uses ProgramEntry. |
| `zjlab_agent/optimization/components/searching/history/store.py` | `byte_equal` | Retain interface | Used by Beam and Greedy or the active history store. |
| `zjlab_agent/optimization/components/searching/mutation/__init__.py` | `byte_equal` | Retain data or package surface | Package marker or stable import surface. |
| `zjlab_agent/optimization/components/searching/mutation/mutator.py` | `byte_equal` | Retain compatibility pending review | Exported legacy search surface. The active Beam/Greedy workflow uses ProgramEntry. |
| `zjlab_agent/optimization/components/searching/sampling/__init__.py` | `byte_equal` | Retain data or package surface | Package marker or stable import surface. |
| `zjlab_agent/optimization/components/searching/sampling/sampler.py` | `byte_equal` | Retain compatibility pending review | Exported legacy search surface. The active Beam/Greedy workflow uses ProgramEntry. |
| `zjlab_agent/optimization/components/searching/strategy/strategy.py` | `byte_equal` | Retain interface | Used by Beam and Greedy or the active history store. |
| `zjlab_agent/performance/__init__.py` | `byte_equal` | Retain data or package surface | Package marker or stable import surface. |
| `zjlab_agent/performance/database/__init__.py` | `byte_equal` | Retain data or package surface | Package marker or stable import surface. |
| `zjlab_agent/performance/database/code_samples/matadd.py` | `byte_equal` | Validate on hardware before rewriting | Kernel source or prompt example with device-specific correctness and timing. |
| `zjlab_agent/performance/database/code_samples/matadd_perst.py` | `byte_equal` | Validate on hardware before rewriting | Kernel source or prompt example with device-specific correctness and timing. |
| `zjlab_agent/performance/database/code_samples/matadd_tma_device.py` | `byte_equal` | Validate on hardware before rewriting | Kernel source or prompt example with device-specific correctness and timing. |
| `zjlab_agent/performance/database/code_samples/matadd_tma_host.py` | `byte_equal` | Validate on hardware before rewriting | Kernel source or prompt example with device-specific correctness and timing. |
| `zjlab_agent/performance/database/code_samples/matmul.py` | `byte_equal` | Validate on hardware before rewriting | Kernel source or prompt example with device-specific correctness and timing. |
| `zjlab_agent/performance/database/code_samples/matmul_sw.py` | `byte_equal` | Validate on hardware before rewriting | Kernel source or prompt example with device-specific correctness and timing. |
| `zjlab_agent/performance/database/code_samples/matmul_tma_host.py` | `byte_equal` | Validate on hardware before rewriting | Kernel source or prompt example with device-specific correctness and timing. |
| `zjlab_agent/performance/database/docs/__init__.py` | `byte_equal` | Retain data or package surface | Package marker or stable import surface. |
| `zjlab_agent/performance/database/docs/on_device_tma.py` | `byte_equal` | Retain data or package surface | Configuration, measured device specifications or reference prompt text. |
| `zjlab_agent/performance/database/docs/on_host_tma.py` | `byte_equal` | Retain data or package surface | Configuration, measured device specifications or reference prompt text. |
| `zjlab_agent/performance/database/docs/persistence.py` | `byte_equal` | Retain data or package surface | Configuration, measured device specifications or reference prompt text. |
| `zjlab_agent/performance/database/docs/pid_swizzle.py` | `byte_equal` | Retain data or package surface | Configuration, measured device specifications or reference prompt text. |
| `zjlab_agent/performance/diagnose_prompt/__init__.py` | `byte_equal` | Retain data or package surface | Package marker or stable import surface. |
| `zjlab_agent/performance/diagnose_prompt/gpu_specs.py` | `ast_equal` | Refactor implementation | Console choices and backend lookup can use the same catalog. |
| `zjlab_agent/performance/diagnose_prompt/gpu_specs_database.py` | `byte_equal` | Retain data or package surface | Configuration, measured device specifications or reference prompt text. |
| `zjlab_agent/performance/profiler/__init__.py` | `byte_equal` | Retain data or package surface | Package marker or stable import surface. |
| `zjlab_agent/performance/roofline/__init__.py` | `byte_equal` | Retain data or package surface | Package marker or stable import surface. |
| `zjlab_agent/platform/__init__.py` | `ast_equal` | Refactored implementation | The previous facade has been replaced with lazy exports from the component catalog. |
| `zjlab_agent/platform/interfaces.py` | `byte_equal` | Refactor implementation | Keep the hardware interfaces. Share Roofline result serialization. |

## Functions and methods

| Current path | Decision | Exact definitions |
| --- | --- | --- |
| `examples/optimize_01_matvec/input.py` | Validate on hardware before rewriting | `_matvec_kernel`, `kernel_function`, `kernel_function.grid` |
| `examples/optimize_01_matvec/problem.py` | Retain regression or reference | `Model.__init__`, `Model.forward`, `get_inputs`, `get_init_inputs` |
| `examples/optimize_01_matvec/test.py` | Retain regression or reference | `_extract_model_params`, `test_kernel` |
| `examples/optimize_02_rmsnorm/input.py` | Validate on hardware before rewriting | `_rmsnorm_nchw_kernel`, `_parse_kernel_args` |
| `examples/optimize_02_rmsnorm/problem.py` | Retain regression or reference | `Model.__init__`, `Model.forward`, `get_inputs`, `get_init_inputs` |
| `examples/optimize_02_rmsnorm/test.py` | Retain regression or reference | `_extract_model_params`, `test_kernel` |
| `examples/optimize_03_max_pooling/input.py` | Validate on hardware before rewriting | `_maxpool3d_kernel`, `_compute_out_dim`, `kernel_function`, `kernel_function.grid` |
| `examples/optimize_03_max_pooling/problem.py` | Retain regression or reference | `Model.__init__`, `Model.forward`, `get_inputs`, `get_init_inputs` |
| `examples/optimize_03_max_pooling/test.py` | Retain regression or reference | `_extract_model_params`, `test_kernel` |
| `examples/run_opt_manager.py` | Refactor implementation | `_discover_strategies`, `_run_strategy` |
| `examples/triton_01_element_add.py` | Refactor implementation | `main` |
| `examples/triton_02_fused_reduction_gemm.py` | Refactor implementation | `main` |
| `examples/triton_03_fused_dcpp.py` | Refactor implementation | `main` |
| `tests/test_autopatch.py` | Retain regression or reference | `TestAutoPatchCudaHacksXPU.test_xpu_strips_cuda_is_available_hack`, `TestAutoPatchCudaHacksXPU.test_xpu_strips_fake_torch_device`, `TestAutoPatchCudaHacksXPU.test_xpu_strips_triton_backends_env`, `TestAutoPatchCudaHacksXPU.test_cuda_platform_does_not_strip_hacks`, `TestAutoPatchCudaHacksXPU.test_xpu_no_change_when_no_hacks_present`, `TestAutoPatchCudaHacksXPU.test_xpu_strips_multiple_hacks` |
| `tests/test_config_consistency.py` | Retain regression or reference | `_get_init_defaults` |
| `tests/test_config_injectable.py` | Retain regression or reference | `sample_func`, `test_config_injectable_all_args_provided`, `test_config_injectable_from_yaml`, `test_config_injectable_partial_override`, `test_config_injectable_missing_required`, `SampleClass.add`, `test_config_injectable_class_method`, `SampleClassDecorated.__init__`, `test_config_injectable_class_init_no_config`, `test_config_injectable_class_init`, `test_config_injectable_class_init_partial`, `test_config_injectable_missing_required_from_yaml`, `ClassWithVarKw.__init__`, `test_var_keyword_no_config`, `test_var_keyword_with_config`, `test_var_keyword_no_extras`, `func_with_var_kw`, `test_var_keyword_function`, `test_var_keyword_yaml_extras_forwarded`, `test_var_keyword_yaml_extras_explicit_override` |
| `tests/test_platform_config.py` | Retain regression or reference | `TestGetPlatform.test_get_platform_xpu`, `TestGetPlatform.test_get_platform_invalid_raises_valueerror`, `TestGetPlatform.test_get_platform_error_shows_available`, `TestGetPlatform.test_get_platform_case_sensitive`, `TestGetPlatformChoices.test_get_platform_choices_contains_cuda_and_xpu`, `TestGetPlatformChoices.test_get_platform_choices_is_sorted`, `TestGetPlatformChoices.test_get_platform_choices_matches_platforms_registry`, `TestPlatformConfigs.test_cuda_device_string`, `TestPlatformConfigs.test_cuda_has_empty_guidance`, `TestPlatformConfigs.test_cuda_has_no_hacks_to_strip`, `TestPlatformConfigs.test_xpu_has_guidance_block`, `TestPlatformConfigs.test_xpu_guidance_warns_against_cuda`, `TestPlatformConfigs.test_xpu_has_kernel_guidance`, `TestPlatformConfigs.test_xpu_has_cuda_hacks_to_strip`, `TestDefaultPlatform.test_default_platform_is_cuda`, `TestDefaultPlatform.test_default_platform_is_valid`, `TestPlatformRegistry.test_platform_names_match_keys`, `TestEdgeCases.test_empty_string_platform_raises`, `TestEdgeCases.test_none_platform_raises`, `TestEdgeCases.test_whitespace_platform_raises`, `TestEdgeCases.test_platform_with_extra_whitespace_raises` |
| `utils/providers/anthropic_provider.py` | Refactor implementation | `AnthropicProvider.__init__`, `AnthropicProvider.is_available` |
| `utils/providers/anthropic_provider.py` | Retain interface | `AnthropicProvider.name` |
| `utils/providers/base.py` | Refactor implementation | `BaseProvider.__init__`, `BaseProvider._get_api_key` |
| `utils/providers/base.py` | Retain interface | `BaseProvider._initialize_client`, `BaseProvider.get_response`, `BaseProvider.get_multiple_responses`, `BaseProvider.is_available`, `BaseProvider.name`, `BaseProvider.supports_multiple_completions`, `BaseProvider.get_max_tokens_limit` |
| `utils/providers/models.py` | Refactor implementation | `_get_or_create_provider`, `get_available_models`, `_get_model_name_to_config` |
| `utils/providers/openai_base.py` | Refactor implementation | `OpenAICompatibleProvider.__init__`, `OpenAICompatibleProvider.is_available` |
| `utils/providers/openai_base.py` | Retain interface | `OpenAICompatibleProvider.supports_multiple_completions` |
| `utils/providers/openai_provider.py` | Retain interface | `OpenAIProvider.name` |
| `utils/providers/relay_provider.py` | Refactor implementation | `RelayProvider.get_multiple_responses`, `RelayProvider.is_available` |
| `utils/providers/relay_provider.py` | Retain interface | `RelayProvider.name`, `RelayProvider.supports_multiple_completions` |
| `zjlab_agent/cli/fusion_ui.py` | Refactor implementation | `FuserAgentUI.run`, `build_interface.generate` |
| `zjlab_agent/cli/generate_kernels.py` | Refactor implementation | `_create_app.update_problem_descriptor`, `_create_app.generate_with_status`, `_create_app.handle_problem_select` |
| `zjlab_agent/cli/optimization_progress.py` | Refactor implementation | `LogCapture.write`, `LogCapture.flush`, `LogCapture.getvalue`, `LogCapture.get_new_lines` |
| `zjlab_agent/cli/optimize_kernels.py` | Refactor implementation | `_get_gpu_choices`, `build_interface.on_optimize._worker` |
| `zjlab_agent/cli/pipeline_ui.py` | Refactor implementation | `_write_temp_problem`, `_maybe_synthesize_problem`, `build_interface._label_to_path` |
| `zjlab_agent/fusion/candidate_process.py` | Refactor implementation | `_kill_process_group`, `_run_candidate_process` |
| `zjlab_agent/fusion/logging_utils.py` | Refactor implementation | `redact` |
| `zjlab_agent/fusion/prompting.py` | Refactor implementation | `_variant_line` |
| `zjlab_agent/fusion/routing.py` | Refactor implementation | `_validate_cfg_models` |
| `zjlab_agent/fusion/runner.py` | Refactor implementation | `_write_sitecustomize_block_network` |
| `zjlab_agent/fusion/stages/extract.py` | Refactor implementation | `_build_llm_prompt_for_shapes` |
| `zjlab_agent/generation/kernel_generation.py` | Refactor implementation | `KernelGenerationAgent.cleanup` |
| `zjlab_agent/optimization/candidate_evaluation.py` | Refactor implementation | `OptimizationWorker._resolve_platform_config` |
| `zjlab_agent/optimization/components/benchmarking/timing.py` | Refactor implementation | `clear_l2_cache` |
| `zjlab_agent/optimization/components/orchestrator/optimization_orchestrator.py` | Refactor implementation | `extract_triton_config`, `OptimizationAttempt.format_for_prompt`, `OptimizationAttempt.from_dict`, `Reflexion.from_dict` |
| `zjlab_agent/optimization/components/prescribing/RAG_based_prescriber.py` | Refactor implementation | `RAGPrescriber._get_openai_client`, `RAGPrescriber._embed_query`, `RAGPrescriber._cosine_similarity` |
| `zjlab_agent/optimization/components/prescribing/bottleneck_analyzer.py` | Refactor implementation | `BottleneckAnalyzer.__init__` |
| `zjlab_agent/optimization/components/profiling/kernel_profiler.py` | Refactor implementation | `KernelProfiler.__init__` |
| `zjlab_agent/optimization/components/profiling/ncu_wrapper_factory.py` | Refactor implementation | `NCUWrapperFactory.__init__` |
| `zjlab_agent/optimization/components/searching/history/json_db.py` | Retain compatibility pending review | `JSONProgramDatabase.get_program` |
| `zjlab_agent/optimization/components/searching/history/models.py` | Retain compatibility pending review | `ProgramEntry.__repr__` |
| `zjlab_agent/optimization/components/searching/history/records.py` | Retain compatibility pending review | `AttemptRecord.__repr__`, `AttemptRecord.to_dict`, `AttemptRecord.from_dict` |
| `zjlab_agent/optimization/components/searching/history/store.py` | Retain interface | `ProgramDatabase.add_program`, `ProgramDatabase.get_program`, `ProgramDatabase.get_top_k`, `ProgramDatabase.get_all`, `ProgramDatabase.sample_inspirations`, `ProgramDatabase.save`, `ProgramDatabase.load`, `ProgramDatabase.count` |
| `zjlab_agent/optimization/components/searching/mutation/mutator.py` | Retain compatibility pending review | `Mutator.build_prompt`, `SimpleMutator.__init__`, `SimpleMutator.build_prompt` |
| `zjlab_agent/optimization/components/searching/sampling/sampler.py` | Retain compatibility pending review | `Sampler.sample_parent`, `Sampler.get_top_inspirations`, `BestSampler.__init__`, `BestSampler.sample_parent`, `BestSampler.get_top_inspirations` |
| `zjlab_agent/optimization/components/searching/strategy/greedy.py` | Refactor implementation | `GreedyStrategy.num_workers_needed`, `GreedyStrategy.initialize`, `GreedyStrategy.select_candidates`, `GreedyStrategy.get_best_program` |
| `zjlab_agent/optimization/components/searching/strategy/recorded.py` | Retain compatibility pending review | `RecordedSearch.should_terminate` |
| `zjlab_agent/optimization/components/searching/strategy/strategy.py` | Retain interface | `SearchStrategy.initialize`, `SearchStrategy.select_candidates`, `SearchStrategy.update_with_results`, `SearchStrategy.get_best_program`, `SearchStrategy.should_terminate`, `SearchStrategy.num_workers_needed`, `SearchStrategy.handle_worker_failure` |
| `zjlab_agent/optimization/search_session.py` | Refactor implementation | `_detect_gpus`, `OptimizationManager._benchmark_pytorch_baseline`, `OptimizationManager._verify_initial_kernel`, `OptimizationManager._benchmark_initial_kernel`, `OptimizationManager._benchmark_pytorch_compile` |
| `zjlab_agent/performance/database/base.py` | Refactor implementation | `OptNode.add_children`, `OptNode.add_parents`, `OptNode.__repr__`, `OptHierarchy.__init__`, `OptHierarchy.get_root` |
| `zjlab_agent/performance/database/code_samples/matadd.py` | Validate on hardware before rewriting | `add_kernel`, `add`, `add.grid` |
| `zjlab_agent/performance/database/code_samples/matadd_perst.py` | Validate on hardware before rewriting | `add_kernel`, `add`, `add.grid` |
| `zjlab_agent/performance/database/code_samples/matadd_tma_device.py` | Validate on hardware before rewriting | `add_kernel`, `add`, `add.alloc_fn`, `add.grid` |
| `zjlab_agent/performance/database/code_samples/matadd_tma_host.py` | Validate on hardware before rewriting | `add_kernel`, `add`, `add.grid` |
| `zjlab_agent/performance/database/code_samples/matmul.py` | Validate on hardware before rewriting | `matmul_kernel`, `matmul`, `matmul.grid` |
| `zjlab_agent/performance/database/code_samples/matmul_sw.py` | Validate on hardware before rewriting | `matmul_kernel`, `matmul`, `matmul.grid` |
| `zjlab_agent/performance/database/code_samples/matmul_tma_host.py` | Validate on hardware before rewriting | `matmul_kernel`, `matmul`, `matmul.grid` |
| `zjlab_agent/performance/diagnose_prompt/gpu_specs.py` | Refactor implementation | `get_gpu_specs` |
| `zjlab_agent/performance/profiler/report.py` | Refactor implementation | `ProfileReport.to_json` |
| `zjlab_agent/performance/roofline/ncu_roofline.py` | Refactor implementation | `RooflineResult.to_dict` |
| `zjlab_agent/platform/interfaces.py` | Refactor implementation | `RooflineResult.to_dict` |
| `zjlab_agent/platform/interfaces.py` | Retain interface | `KernelVerifier.verify`, `KernelBenchmarker.benchmark_kernel`, `KernelBenchmarker.benchmark_reference`, `KernelBenchmarker.benchmark_reference_compiled`, `WorkerRunner.run_workers`, `AcceleratorSpecsProvider.get_specs`, `KernelProfilerBase.profile_kernel`, `RooflineAnalyzerBase.analyze`, `RooflineAnalyzerBase.should_stop`, `RooflineAnalyzerBase.reset_history`, `BottleneckAnalyzerBase.analyze`, `RAGPrescriberBase.retrieve`, `RAGPrescriberBase.build_context` |
| `zjlab_agent/platform/noop.py` | Retain regression or reference | `NoOpVerifier.verify`, `NoOpWorkerRunner.run_workers`, `NoOpSpecsProvider.get_specs`, `NoOpProfiler.profile_kernel`, `NoOpRooflineAnalyzer.analyze`, `NoOpRooflineAnalyzer.should_stop`, `NoOpRooflineAnalyzer.reset_history`, `NoOpBottleneckAnalyzer.__init__`, `NoOpBottleneckAnalyzer.analyze`, `NoOpRAGPrescriber.retrieve`, `NoOpRAGPrescriber.build_context` |
| `zjlab_agent/platform/nvidia.py` | Refactor implementation | `NvidiaVerifier.__init__`, `NvidiaBenchmarker.__init__`, `NvidiaBenchmarker._get_benchmarker`, `NvidiaAcceleratorSpecsProvider.get_specs` |
| `zjlab_agent/platform/registry.py` | Refactor implementation | `PlatformRegistry.create_from_config` |
| `zjlab_agent/platform/registry.py` | Retain compatibility pending review | `PlatformRegistry.__init__`, `PlatformRegistry.register`, `PlatformRegistry.list_components` |
| `zjlab_agent/platform_config.py` | Retain interface | `get_platform`, `get_platform_choices` |
| `zjlab_agent/prompt_manager.py` | Refactor implementation | `PromptManager.render_reflexion_prompt`, `PromptManager.render_triton_guidelines`, `PromptManager.render_custom_template`, `PromptManager.list_templates`, `PromptManager.add_template`, `PromptManager.reload_templates` |
| `zjlab_agent/verification/candidate_validation.py` | Refactor implementation | `VerificationWorker._strip_comments_and_strings` |
