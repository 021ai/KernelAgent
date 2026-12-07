"""Audit inherited implementations after package and module relocations."""

from __future__ import annotations

import argparse
import ast
import collections
import csv
import difflib
import hashlib
import io
import os
import subprocess
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory


MOVED = {
    "triton_kernel_agent/agent.py": "triton_kernel_agent/generation/pipeline.py",
    "triton_kernel_agent/manager.py": "triton_kernel_agent/verification/coordinator.py",
    "triton_kernel_agent/worker.py": "triton_kernel_agent/verification/worker.py",
    "triton_kernel_agent/opt_manager.py": "triton_kernel_agent/optimization/session.py",
    "triton_kernel_agent/opt_worker.py": "triton_kernel_agent/optimization/candidate_worker.py",
    "Fuser/pipeline.py": "Fuser/stages/pipeline.py",
    "Fuser/subgraph_extractor.py": "Fuser/stages/extract.py",
    "Fuser/dispatch_kernel_agent.py": "Fuser/stages/dispatch.py",
    "Fuser/compose_end_to_end.py": "Fuser/stages/compose.py",
    "governance/task_contract.schema.json": "triton_kernel_agent/resources/task_contract.schema.json",
}


SYMBOL_DESTINATIONS = {
    ("kernel_perf_agent/kernel_opt/profiler/ncu_profiler.py", name): (
        "kernel_perf_agent/kernel_opt/profiler/metric_table.py",
        "_json_value" if name == "metrics_to_prompt._safe" else name,
    )
    for name in (
        "_apply_selection_policy", "_filter_by_kernel_names",
        "load_ncu_metrics", "metrics_to_prompt", "metrics_to_prompt._safe",
    )
}
SYMBOL_DESTINATIONS[("triton_kernel_agent/platform/musa.py", "parse_mcu_metrics")] = (
    "kernel_perf_agent/kernel_opt/profiler/mcu_table.py", "parse_mcu_metrics"
)


for name in ("fuser_ui", "optimization_ui", "pipeline_ui"):
    SYMBOL_DESTINATIONS[(f"scripts/{name}.py", "_list_kernelbench_problems")] = (
        "zjlab_agent/cli/problem_catalog.py", "discover_kernelbench",
    )
for name in ("fusion_ui", "optimize_kernels", "pipeline_ui"):
    SYMBOL_DESTINATIONS[(f"zjlab_agent/cli/{name}.py", "_list_kernelbench_problems")] = (
        "zjlab_agent/cli/problem_catalog.py", "discover_kernelbench",
    )


SYMBOL_DESTINATIONS[("tests/test_oink_plugin.py", "test_oink_rmsnorm_sm100_correctness")] = (
    "deferred/blackwell/oink/tests/test_direct_registration.py",
    "test_oink_rmsnorm_sm100_correctness",
)

for filename, symbols in {
    "plot_quack_style_svg.py": {
        "_load_json": ("report_data.py", "BenchmarkResult.read"),
        "_gbps_from_row": ("report_data.py", "bandwidth_gbps"),
        "_aggregate_by_shape": ("report_data.py", "paired_throughput"),
    },
    "summarize_results.py": {
        "_load_json": ("report_data.py", "BenchmarkResult.read"),
        "_fmt_cell": ("summarize_results.py", "_display"),
        "_md_table": ("summarize_results.py", "_table"),
        "_geomean": ("summarize_results.py", "_speedup_lines"),
        "_collect_error_prefixes": ("summarize_results.py", "_errors"),
        "_summarize_error_stats": ("summarize_results.py", "_errors"),
    },
}.items():
    for symbol, (module, new_name) in symbols.items():
        reports = "oink/benchmarks/readme"
        SYMBOL_DESTINATIONS[(f"{reports}/{filename}", symbol)] = (f"{reports}/{module}", new_name)


OINK_BENCHMARKS = "oink/benchmarks/benchmark"
DEFERRED_OINK_BENCHMARKS = f"deferred/blackwell/{OINK_BENCHMARKS}"
for module, symbols in {
    "measurement": (
        "_try_git_sha", "collect_device_meta", "ensure_blackwell_arch_env",
        "detect_hbm_peak_gbps", "do_bench_triton", "do_bench_cuda_graph",
        "ensure_oink_src_on_path",
    ),
    "workloads": (
        "parse_dtype", "parse_configs", "quack_suite_configs", "dsv4_norm_configs",
        "dsv4_hidden_norm_configs",
    ),
    "result_io": ("write_csv", "write_json"),
    "numerics": (
        "iter_row_blocks", "ErrorStatsAccumulator.__init__", "ErrorStatsAccumulator.update",
        "ErrorStatsAccumulator.finalize", "error_stats_to_row",
    ),
}.items():
    for directory in (OINK_BENCHMARKS, DEFERRED_OINK_BENCHMARKS):
        for symbol in symbols:
            SYMBOL_DESTINATIONS[(f"{directory}/bench_utils.py", symbol)] = (
                f"{DEFERRED_OINK_BENCHMARKS}/{module}.py", symbol,
            )

for directory in (OINK_BENCHMARKS, DEFERRED_OINK_BENCHMARKS):
    for name in (
        "cross_entropy", "fused_add_rmsnorm", "layernorm", "layernorm_bwd",
        "rmsnorm", "rmsnorm_bwd", "softmax",
    ):
        SYMBOL_DESTINATIONS[(f"{directory}/benchmark_{name}_sm100.py", "dsv3_configs")] = (
            f"{DEFERRED_OINK_BENCHMARKS}/workloads.py", "dsv3_shapes",
        )
    for name in ("parse_dtype", "parse_configs", "quack_suite_configs", "do_bench_triton"):
        module = "measurement" if name == "do_bench_triton" else "workloads"
        SYMBOL_DESTINATIONS[(f"{directory}/benchmark_rmsnorm_bwd_sm100.py", name)] = (
            f"{DEFERRED_OINK_BENCHMARKS}/{module}.py", name,
        )


for directory in (OINK_BENCHMARKS, DEFERRED_OINK_BENCHMARKS):
    for symbol in ("_add_backend_result", "BenchResult.tbps"):
        SYMBOL_DESTINATIONS[(f"{directory}/benchmark_layernorm_bwd_sm100.py", symbol)] = (
            f"{DEFERRED_OINK_BENCHMARKS}/result_io.py", "throughput_fields",
        )

for root in ("triton_kernel_agent", "zjlab_agent"):
    nvidia_module = f"{root}/platform/nvidia.py"
    for method, target in (("__init__", "__init__"), ("_get_delegate", "_create_analyzer")):
        SYMBOL_DESTINATIONS[(nvidia_module, f"NvidiaRooflineAnalyzer.{method}")] = (
            "zjlab_agent/platform/diagnostics.py", f"UtilizationRooflineAnalyzer.{target}",
        )
    for method in ("analyze", "should_stop", "reset_history"):
        SYMBOL_DESTINATIONS[(nvidia_module, f"NvidiaRooflineAnalyzer.{method}")] = (
            "zjlab_agent/platform/interfaces.py", f"RooflineAnalyzerBase.{method}",
        )
    for method in ("__init__", "_get_delegate", "retrieve", "build_context"):
        name = "_delegate" if method == "_get_delegate" else method
        SYMBOL_DESTINATIONS[(nvidia_module, f"NvidiaRAGPrescriber.{method}")] = (
            "zjlab_agent/platform/diagnostics.py", f"OptimizationRAGPrescriber.{name}",
        )
    for name in ("Verifier", "Benchmarker", "WorkerRunner", "Profiler", "RAGPrescriber"):
        SYMBOL_DESTINATIONS[(f"{root}/platform/noop.py", f"NoOp{name}.__init__")] = (
            "zjlab_agent/platform/noop.py", "_DryRunComponent.__init__",
        )


for prefix in ("", "deferred/blackwell/"):
    package = f"{prefix}oink/src/kernelagent_oink"
    destination = "deferred/blackwell/oink/src/kernelagent_oink"
    for old, new in (
        ("_env_truthy", "env_enabled"), ("_infer_cuda_device_index", "cuda_device_index"),
        ("_compute_cutedsl_arch", "cutedsl_arch"), ("_check_and_setup", "prepare_runtime"),
    ):
        SYMBOL_DESTINATIONS[(f"{package}/__init__.py", old)] = (f"{destination}/device_support.py", new)
    for old, new in (
        ("_matrix_dimensions", "_RmsLayout.from_input"),
        ("_reshape_2d", "_RmsLayout.matrix"), ("_flatten_rstd", "_RmsLayout.statistics_vector"),
    ):
        SYMBOL_DESTINATIONS[(f"{package}/aten_override.py", old)] = (f"{destination}/aten_override.py", new)
    for name in ("_panel_files_for_suite", "_layernorm_file_for_suite"):
        SYMBOL_DESTINATIONS[(f"{prefix}oink/benchmarks/readme/plot_quack_style_svg.py", name)] = (
            "deferred/blackwell/oink/benchmarks/readme/plot_quack_style_svg.py", "panel_files",
        )


for module in ("scripts/optimization_ui.py", "zjlab_agent/cli/optimize_kernels.py"):
    for old, new in (
        ("_tail_worker_logs", "tail_worker_logs"), ("_parse_log_for_status", "format_log_status"),
        *[(f"_LogCapture.{method}", f"LogCapture.{method}") for method in (
            "__init__", "write", "flush", "getvalue", "get_new_lines",
        )],
    ):
        SYMBOL_DESTINATIONS[(module, old)] = ("zjlab_agent/cli/optimization_progress.py", new)
    SYMBOL_DESTINATIONS[(module, "_env_var_for_model")] = (
        "zjlab_agent/cli/model_selection.py", "model_key_variable",
    )

for module, controller in (
    ("scripts/triton_ui.py", "TritonKernelUI"),
    ("scripts/kernel_ui.py", "TritonKernelUI"),
    ("scripts/fuser_ui.py", "FuserAgentUI"),
    ("zjlab_agent/cli/generate_kernels.py", "TritonKernelUI"),
    ("zjlab_agent/cli/fusion_ui.py", "FuserAgentUI"),
):
    for method, destination in (("_get_provider_choices", "ModelCatalog.providers"), ("_provider_env_var", "provider_key_variable")):
        SYMBOL_DESTINATIONS[(module, f"{controller}.{method}")] = (
            "zjlab_agent/cli/model_selection.py", destination,
        )


for root in (
    "triton_kernel_agent/opt_worker_component/searching/strategy",
    "zjlab_agent/optimization/components/searching/strategy",
):
    for filename, name in (("beam_search", "BeamSearchStrategy"), ("greedy", "GreedyStrategy")):
        SYMBOL_DESTINATIONS[(f"{root}/{filename}.py", f"{name}.handle_worker_failure")] = (
            "zjlab_agent/optimization/components/searching/strategy/recorded.py",
            "RecordedSearch.handle_worker_failure",
        )
    SYMBOL_DESTINATIONS[(f"{root}/beam_search.py", "BeamSearchStrategy._verified_programs")] = (
        "zjlab_agent/optimization/components/searching/strategy/beam_search.py",
        "BeamSearchStrategy._record_round",
    )


for legacy, current, moves in (
    ("Fuser/runner.py", "zjlab_agent/fusion/runner.py", {
        "_read_all_text_bounded": ("artifacts/files.py", "read_text_prefix"),
    }),
    ("Fuser/worker.py", "zjlab_agent/fusion/worker.py", {
        "_tail_text": ("artifacts/files.py", "read_text_tail"),
    }),
    ("Fuser/subgraph_extractor.py", "zjlab_agent/fusion/stages/extract.py", {
        "_load_code_from_tar": ("artifacts/files.py", "read_winner_code"),
    }),
    ("scripts/fuser_ui.py", "zjlab_agent/cli/fusion_ui.py", {
        "_load_code_from_tar": ("artifacts/files.py", "read_winner_code"),
        "_create_zip_from_tar": ("artifacts/files.py", "zip_from_tar"),
        "_format_classes_summary": ("cli/fusion_presenter.py", "format_module_summary"),
        "_format_classes_summary.base_name": ("cli/fusion_presenter.py", "_base_name"),
        "_compose_run_info": ("cli/fusion_presenter.py", "format_run_info"),
        "FuserAgentUI._format_fuser_subgraphs_markdown": ("cli/fusion_presenter.py", "format_subgraphs"),
        "FuserAgentUI._format_fuser_subgraphs_markdown.op_str": ("cli/fusion_presenter.py", "_format_operation"),
    }),
    ("Fuser/event_adapter.py", "zjlab_agent/fusion/event_adapter.py", {
        "EventAdapter._append_event": ("fusion/event_journal.py", "EventJournal.append"),
        "EventAdapter._flush": ("fusion/event_journal.py", "EventJournal._write_locked"),
        "EventAdapter._flusher_thread": ("fusion/event_journal.py", "EventJournal._poll"),
    }),
    ("Fuser/compose_end_to_end.py", "zjlab_agent/fusion/stages/compose.py", {
        "_build_composition_prompt": ("fusion/composition_prompts.py", "build_composition_prompt"),
        "_build_refinement_prompt": ("fusion/composition_prompts.py", "build_refinement_prompt"),
        "_build_musa_composition_prompt": ("fusion/composition_prompts.py", "build_musa_composition_prompt"),
        "_build_musa_refinement_prompt": ("fusion/composition_prompts.py", "build_musa_refinement_prompt"),
        "_summarize_subgraphs_for_prompt": ("fusion/composition_prompts.py", "summarize_subgraphs"),
        "_auto_patch_common_triton_issues": ("fusion/triton_repairs.py", "repair_triton_source"),
    }),
):
    for location in (legacy, current):
        for name, (destination, symbol) in moves.items():
            SYMBOL_DESTINATIONS[(location, name)] = (f"zjlab_agent/{destination}", symbol)

for path in (
    "triton_kernel_agent/opt_worker_component/benchmarking/kernel_subprocess.py",
    "zjlab_agent/optimization/components/benchmarking/kernel_subprocess.py",
):
    for name, symbol in (
        ("_extract_model_params", "extract_model_arguments"),
        ("_prepare_kernel", "prepare_kernel_call"),
        ("_prepare_kernel.kernel_with_model_varargs", "_bind_arguments.invoke_with_weights"),
        ("_prepare_kernel.kernel_with_model", "_bind_arguments.invoke_by_name"),
    ):
        SYMBOL_DESTINATIONS[(path, name)] = (
            "zjlab_agent/optimization/components/benchmarking/kernel_binding.py", symbol,
        )


for path in (
    "triton_kernel_agent/opt_worker_component/profiling/kernel_profiler.py",
    "zjlab_agent/optimization/components/profiling/kernel_profiler.py",
):
    for method in ("to_dict", "to_json"):
        SYMBOL_DESTINATIONS[(path, f"ProfilerResults.{method}")] = (
            "zjlab_agent/performance/profiler/report.py", f"ProfileReport.{method}",
        )
for root in ("triton_kernel_agent", "zjlab_agent"):
    SYMBOL_DESTINATIONS[(f"{root}/platform/musa.py", "MusaProfilerResults.to_dict")] = (
        "zjlab_agent/performance/profiler/report.py", "ProfileReport.to_dict",
    )
    for method in ("_get_delegate", "_profiler", "profile_kernel"):
        implementation = "profile_kernel" if method == "profile_kernel" else "__init__"
        SYMBOL_DESTINATIONS[(f"{root}/platform/nvidia.py", f"NvidiaKernelProfiler.{method}")] = (
            "zjlab_agent/optimization/components/profiling/kernel_profiler.py", f"KernelProfiler.{implementation}",
        )


for prefix in ("kernel_perf_agent/kernel_opt", "zjlab_agent/performance"):
    for name in ("BottleneckResult.to_dict", "parse_bottleneck_response", "_parse_bottleneck_list"):
        SYMBOL_DESTINATIONS[(f"{prefix}/diagnose_prompt/judger_prompt.py", name)] = (
            "zjlab_agent/performance/diagnose_prompt/bottleneck_results.py", name,
        )
for prefix in ("triton_kernel_agent/opt_worker_component", "zjlab_agent/optimization/components"):
    for module, name in (
        ("orchestrator/optimization_orchestrator", "_get_triton_kernel_metrics"),
        ("prescribing/bottleneck_analyzer", "_primary_metrics"),
    ):
        SYMBOL_DESTINATIONS[(f"{prefix}/{module}.py", name)] = (
            "zjlab_agent/performance/diagnose_prompt/profile_selection.py", "primary_metrics",
        )


for path in (
    "Fuser/dispatch_kernel_agent.py", "Fuser/stages/dispatch.py", "zjlab_agent/fusion/stages/dispatch.py",
):
    for old, new in {
        "_shape_list": "_dimensions",
        "_fmt_shape": "format_shape",
        "_py_tuple": "_format_tuple",
        "_pick_weights": "_weight_metadata",
        "_build_reference_code": "build_reference",
    }.items():
        SYMBOL_DESTINATIONS[(path, old)] = ("zjlab_agent/fusion/reference_code.py", new)


for search_root in (
    "triton_kernel_agent/opt_worker_component/searching",
    "zjlab_agent/optimization/components/searching",
):
    current_search = "zjlab_agent/optimization/components/searching"
    previous_fingerprint = f"{search_root}/ptx_fingerprint.py"
    previous_beam = f"{search_root}/strategy/beam_search.py"
    for name, destination in {
        "normalize_ptx._register_sub": "_canonical_names._register",
        "normalize_ptx._label_sub": "_canonical_names._label",
        "_find_ptx_files": "ptx_hash_from_cache",
    }.items():
        SYMBOL_DESTINATIONS[(previous_fingerprint, name)] = (
            f"{current_search}/kernel_identity.py", destination,
        )
    for name, (module, destination) in {
        "select_candidates": ("strategy/beam_dispatch.py", "BeamDispatch.requests"),
        "_effective_num_parents": ("strategy/beam_dispatch.py", "BeamExpansion._dispatch"),
        "_dedup_by_ptx": ("kernel_identity.py", "fastest_by_ptx"),
        "should_terminate": ("strategy/recorded.py", "RecordedSearch.should_terminate"),
    }.items():
        SYMBOL_DESTINATIONS[(previous_beam, f"BeamSearchStrategy.{name}")] = (
            f"{current_search}/{module}", destination,
        )
SYMBOL_DESTINATIONS[("zjlab_agent/optimization/components/searching/history/json_db.py", "_latency")] = (
    "zjlab_agent/optimization/components/searching/history/models.py", "program_runtime",
)


for package in ("triton_kernel_agent", "zjlab_agent"):
    for name, module, target in (
        ("format_test_code_for_llm", "prompt_context.py", "format_test_code_for_llm"),
        ("_write_kernel_file", "artifacts/source_files.py", "write_kernel_source"),
        ("_save_debug_file", "artifacts/source_files.py", "save_debug_text"),
        ("_run_test_process", "verification/test_process.py", "_execute_script"),
        ("_run_test_multiprocess", "verification/test_process.py", "run_test_scripts"),
        ("_call_llm", "optimization/components/prescribing/bottleneck_analyzer.py", "BottleneckWorkflow.analyze"),
    ):
        SYMBOL_DESTINATIONS[(f"{package}/worker_util.py", name)] = (
            f"zjlab_agent/{module}", target,
        )
    SYMBOL_DESTINATIONS[(f"{package}/prompt_manager.py", "PromptManager._load_templates")] = (
        "zjlab_agent/prompt_templates.py", "load_prompt_templates",
    )
    SYMBOL_DESTINATIONS[(f"{package}/prompt_manager.py", "PromptManager._template_family")] = (
        "zjlab_agent/prompt_templates.py", "operator_template",
    )
    SYMBOL_DESTINATIONS[(f"{package}/prompt_manager.py", "PromptManager._problem_prompt_context")] = (
        "zjlab_agent/prompt_manager.py", "PromptManager._render_kernel_prompt",
    )
    SYMBOL_DESTINATIONS[(f"{package}/platform/registry.py", "_register_builtins")] = (
        "zjlab_agent/platform/component_catalog.py", "built_in_components",
    )

for name, target in {
    "normalize_reasoning_effort": "normalize_reasoning_effort",
    "_configured_reasoning_effort": "_reasoning_effort",
    "OpenAICompatibleProvider._build_responses_params": "responses_parameters",
    "OpenAICompatibleProvider._build_api_params": "chat_parameters",
}.items():
    SYMBOL_DESTINATIONS[("utils/providers/openai_base.py", name)] = (
        "utils/providers/openai_wire.py", target,
    )

for package in ("Fuser", "zjlab_agent/fusion"):
    for name, target in (
        ("ensure_abs_regular_file", "resolve_problem_file"),
        ("make_run_dirs", "prepare_run_workspace"),
    ):
        SYMBOL_DESTINATIONS[(f"{package}/paths.py", name)] = (
            "zjlab_agent/fusion/run_workspace.py", target,
        )
    for filename, name, target in (
        ("config.py", "new_run_id", "prepare_run_workspace"),
        ("cli.py", "_load_dotenv_if_present", "load_local_environment"),
    ):
        SYMBOL_DESTINATIONS[(f"{package}/{filename}", name)] = (
            "zjlab_agent/fusion/run_workspace.py", target,
        )
    for config in ("OrchestratorConfig", "WorkerConfig"):
        SYMBOL_DESTINATIONS[(f"{package}/config.py", f"{config}.platform_config")] = (
            "zjlab_agent/targets/devices.py", "get_platform",
        )
    SYMBOL_DESTINATIONS[(f"{package}/config.py", "_TargetConfiguration.platform_config")] = (
        "zjlab_agent/targets/devices.py", "get_platform",
    )


for filename in ("scripts/optimization_ui.py", "zjlab_agent/cli/optimize_kernels.py"):
    for name, module, target in (
        ("_discover_examples", "problem_catalog.py", "optimization_examples"),
        ("_build_input_choices", "optimize_kernels.py", "build_interface"),
        ("_build_status_markdown", "optimization_report.py", "optimization_summary"),
        ("_build_per_round_html", "optimization_report.py", "render_round_winners"),
        ("build_interface._parse_strategy", "optimize_kernels.py", "_strategy_options"),
    ):
        SYMBOL_DESTINATIONS[(filename, name)] = (f"zjlab_agent/cli/{module}", target)
    SYMBOL_DESTINATIONS[(filename, "build_interface._read_file")] = (
        "zjlab_agent/artifacts/files.py", "read_optional_source",
    )


for filename in ("scripts/triton_ui.py", "scripts/kernel_ui.py", "zjlab_agent/cli/generate_kernels.py"):
    for name, target in {
        "_format_logs": "_summary",
        "_format_error_logs": "_summary",
        "_format_session_info": "_session_information",
        "_create_download_info": "_download_information",
    }.items():
        SYMBOL_DESTINATIONS[(filename, f"TritonKernelUI.{name}")] = (
            "zjlab_agent/cli/generation_report.py", target,
        )

for prefix in ("triton_kernel_agent/opt_worker_component", "zjlab_agent/optimization/components"):
    for name, target in {
        "__init__": "DeviceBenchmarkLock.__init__",
        "__enter__": "DeviceBenchmarkLock.hold",
        "__exit__": "DeviceBenchmarkLock.hold",
    }.items():
        SYMBOL_DESTINATIONS[(f"{prefix}/benchmarking/benchmark.py", f"BenchmarkLockManager.{name}")] = (
            "zjlab_agent/optimization/components/benchmarking/device_lock.py", target,
        )

for name, target in {
    "_merge_args": "_bind_arguments",
    "config_injectable.new_init": "_configured_call.invoke",
    "config_injectable.wrapper": "_configured_call.invoke",
}.items():
    SYMBOL_DESTINATIONS[("utils/config_injectable.py", name)] = ("utils/config_injectable.py", target)


for filename in ("Fuser/worker.py", "zjlab_agent/fusion/worker.py"):
    SYMBOL_DESTINATIONS[(filename, "_ensure_dirs")] = (
        "zjlab_agent/fusion/run_workspace.py", "prepare_worker_workspace",
    )
    SYMBOL_DESTINATIONS[(filename, "_write_json")] = (
        "zjlab_agent/artifacts/files.py", "write_json_snapshot",
    )


for location in (
    "kernel_perf_agent/kernel_opt/diagnose_prompt/gpu_specs.py",
    "zjlab_agent/performance/diagnose_prompt/gpu_specs.py",
):
    SYMBOL_DESTINATIONS[(location, "get_gpu_specs")] = (
        "zjlab_agent/performance/diagnose_prompt/device_catalog.py", "get_gpu_specs",
    )

for location in ("scripts/optimization_ui.py", "zjlab_agent/cli/optimize_kernels.py"):
    SYMBOL_DESTINATIONS[(location, "_get_gpu_choices")] = (
        "zjlab_agent/performance/diagnose_prompt/device_catalog.py", "gpu_names",
    )

for location in (
    "triton_kernel_agent/platform/interfaces.py",
    "zjlab_agent/platform/interfaces.py",
    "kernel_perf_agent/kernel_opt/roofline/ncu_roofline.py",
    "zjlab_agent/performance/roofline/ncu_roofline.py",
):
    SYMBOL_DESTINATIONS[(location, "RooflineResult.to_dict")] = (
        "zjlab_agent/artifacts/files.py", "DataclassSnapshot.to_dict",
    )


for package in (
    "triton_kernel_agent/opt_worker_component",
    "zjlab_agent/optimization/components",
):
    orchestration = f"{package}/orchestrator/optimization_orchestrator.py"
    for old, new_module, new in (
        ("extract_triton_config", "triton_parameters.py", "extract_triton_config"),
        ("OptimizationAttempt.format_for_prompt", "attempt_records.py", "OptimizationAttempt.format_for_prompt"),
        ("OptimizationAttempt.from_dict", "attempt_records.py", "SavedRecord.from_dict"),
        ("Reflexion.from_dict", "attempt_records.py", "SavedRecord.from_dict"),
        ("Reflexion.format_for_prompt", "attempt_records.py", "Reflexion.format_for_prompt"),
    ):
        SYMBOL_DESTINATIONS[(orchestration, old)] = (f"zjlab_agent/optimization/{new_module}", new)
    previous_rag = f"{package}/prescribing/RAG_based_prescriber.py"
    for before, after in (
        ("RAGPrescriber._get_openai_client", "RAGPrescriber._embedding_client"),
        ("RAGPrescriber._cosine_similarity", "RAGPrescriber.retrieve"),
    ):
        SYMBOL_DESTINATIONS[(previous_rag, before)] = (
            "zjlab_agent/optimization/components/prescribing/knowledge_retrieval.py", after,
        )

for module in ("scripts/pipeline_ui.py", "zjlab_agent/cli/pipeline_ui.py"):
    for old, destination, new in (
        ("_write_temp_problem", "problem_sources.py", "store_problem_source"),
        ("_maybe_synthesize_problem", "problem_sources.py", "prepare_pipeline_problem"),
        ("build_interface._label_to_path", "pipeline_ui.py", "PipelineUI.problem_path"),
    ):
        SYMBOL_DESTINATIONS[(module, old)] = (f"zjlab_agent/cli/{destination}", new)

for module in ("scripts/triton_ui.py", "scripts/kernel_ui.py", "zjlab_agent/cli/generate_kernels.py"):
    SYMBOL_DESTINATIONS[(module, "_create_app.update_problem_descriptor")] = (
        "zjlab_agent/cli/problem_sources.py", "read_problem_descriptor",
    )
    SYMBOL_DESTINATIONS[(module, "_create_app.generate_with_status")] = (
        "zjlab_agent/cli/generate_kernels.py", "TritonKernelUI.generate_with_status",
    )


for module, provider in (
    ("openai_base.py", "OpenAICompatibleProvider"),
    ("anthropic_provider.py", "AnthropicProvider"),
):
    for method in ("_initialize_client", "is_available"):
        SYMBOL_DESTINATIONS[(f"utils/providers/{module}", f"{provider}.{method}")] = (
            "utils/providers/sdk_client.py", f"SDKProvider.{method}",
        )
SYMBOL_DESTINATIONS[("utils/providers/anthropic_provider.py", "AnthropicProvider.__init__")] = (
    "utils/providers/base.py", "BaseProvider.__init__",
)

for source in ("Fuser/subgraph_extractor.py", "Fuser/stages/extract.py", "zjlab_agent/fusion/stages/extract.py"):
    SYMBOL_DESTINATIONS[(source, "_build_llm_prompt_for_shapes")] = (
        "zjlab_agent/fusion/shape_prompt.py", "build_shape_prompt",
    )
for source in ("Fuser/prompting.py", "zjlab_agent/fusion/prompting.py"):
    SYMBOL_DESTINATIONS[(source, "_variant_line")] = (
        "zjlab_agent/fusion/prompting.py", "build_user_prompt",
    )
SYMBOL_DESTINATIONS[("zjlab_agent/fusion/composition_prompts.py", "_fenced")] = (
    "zjlab_agent/fusion/prompt_blocks.py", "fenced_source",
)
for old, new in (("_discover_strategies", "_strategy_configs"), ("_run_strategy", "_optimize_with_config")):
    SYMBOL_DESTINATIONS[("examples/run_opt_manager.py", old)] = ("examples/run_opt_manager.py", new)


for source in (
    "triton_kernel_agent/opt_manager.py",
    "triton_kernel_agent/optimization/session.py",
    "zjlab_agent/optimization/search_session.py",
):
    SYMBOL_DESTINATIONS[(source, "_detect_gpus")] = (
        "zjlab_agent/platform/device_visibility.py", "cuda_device_ids",
    )
    for method, caller in (
        ("_benchmark_pytorch_baseline", "run_optimization"),
        ("_benchmark_pytorch_compile", "run_optimization"),
        ("_verify_initial_kernel", "run_optimization"),
        ("_benchmark_initial_kernel", "_benchmark_initial_kernel_samples"),
    ):
        SYMBOL_DESTINATIONS[(source, f"OptimizationManager.{method}")] = (
            "zjlab_agent/optimization/search_session.py", f"OptimizationManager.{caller}",
        )


for source in ("triton_kernel_agent/prompt_manager.py", "zjlab_agent/prompt_manager.py"):
    for old, new in (("_load_templates", "_read_files"), ("_specialized_template", "kernel")):
        SYMBOL_DESTINATIONS[(source, f"PromptManager.{old}")] = (
            "zjlab_agent/prompt_templates.py", f"PromptTemplateCatalog.{new}",
        )


for source in ("triton_kernel_agent/platform/nvidia.py", "zjlab_agent/platform/nvidia.py"):
    for old, new in (
        ("_get_benchmarker", "_new_benchmark"),
        ("_materialize", "_write_source"),
        ("_record_kernel_measurement", "_record_kernel_measurement"),
        ("_reported_time", "_reported_time"),
        ("benchmark_kernel", "benchmark_kernel"),
        ("benchmark_kernel_samples", "benchmark_kernel_samples"),
        ("benchmark_pair", "benchmark_pair"),
        ("benchmark_reference", "benchmark_reference"),
        ("benchmark_reference_compiled", "benchmark_reference_compiled"),
    ):
        SYMBOL_DESTINATIONS[(source, f"NvidiaBenchmarker.{old}")] = (
            "zjlab_agent/platform/cuda_measurements.py", f"NvidiaBenchmarker.{new}",
        )
for source in ("scripts/optimization_ui.py", "zjlab_agent/cli/optimize_kernels.py"):
    SYMBOL_DESTINATIONS[(source, "build_interface.on_optimize._worker")] = (
        "zjlab_agent/cli/optimization_progress.py", "stream_optimization.complete",
    )


SYMBOL_DESTINATIONS[("utils/providers/base.py", "BaseProvider._get_api_key")] = (
    "utils/providers/base.py", "_environment_key",
)
SYMBOL_DESTINATIONS[("utils/providers/relay_provider.py", "RelayProvider._handle_request")] = (
    "utils/providers/relay_provider.py", "RelayProvider._send_request",
)


for source in ("Fuser/runner_util.py", "Fuser/candidate_process.py", "zjlab_agent/fusion/candidate_process.py"):
    SYMBOL_DESTINATIONS[(source, "_kill_process_group")] = (
        "zjlab_agent/fusion/candidate_process.py", "_stop_candidate_group",
    )
    SYMBOL_DESTINATIONS[(source, "_run_candidate_process")] = (
        "zjlab_agent/fusion/child_runtime.py", "execute_candidate",
    )
for source in ("Fuser/runner.py", "zjlab_agent/fusion/runner.py"):
    SYMBOL_DESTINATIONS[(source, "_write_sitecustomize_block_network")] = (
        "zjlab_agent/fusion/child_runtime.py", "write_network_guard",
    )
for source in (
    "triton_kernel_agent/worker.py", "triton_kernel_agent/verification/worker.py",
    "zjlab_agent/verification/candidate_validation.py",
):
    SYMBOL_DESTINATIONS[(source, "VerificationWorker._strip_comments_and_strings")] = (
        "zjlab_agent/verification/compute_policy.py", "find_pytorch_fallback",
    )


for package in (
    "triton_kernel_agent/opt_worker_component/searching",
    "zjlab_agent/optimization/components/searching",
):
    for module, symbols in {
        "history/records": ("AttemptRecord.__repr__", "AttemptRecord.to_dict", "AttemptRecord.from_dict"),
        "mutation/mutator": ("Mutator.build_prompt", "SimpleMutator.build_prompt"),
        "sampling/sampler": (
            "Sampler.sample_parent", "Sampler.get_top_inspirations",
            "BestSampler.sample_parent", "BestSampler.get_top_inspirations",
        ),
    }.items():
        for symbol in symbols:
            SYMBOL_DESTINATIONS[(f"{package}/{module}.py", symbol)] = (
                "zjlab_agent/optimization/components/searching/legacy_attempts.py", symbol,
            )


SYMBOL_DESTINATIONS[("utils/providers/models.py", "_provider_classes")] = (
    "utils/providers/models.py", "_resolve_model_config",
)
for source in ("triton_kernel_agent/platform/registry.py", "zjlab_agent/platform/registry.py"):
    SYMBOL_DESTINATIONS[(source, "_register_builtins")] = (
        "zjlab_agent/platform/registry.py", "PlatformRegistry.__init__",
    )


SYMBOL_DESTINATIONS[
    ("zjlab_agent/optimization/components/searching/history/json_db.py", "JSONProgramDatabase._select")
] = ("zjlab_agent/optimization/components/searching/history/store.py", "ProgramIndex.select")
for name in (
    "test_xpu_strips_cuda_is_available_hack", "test_xpu_strips_fake_torch_device",
    "test_xpu_strips_triton_backends_env", "test_cuda_platform_does_not_strip_hacks",
    "test_xpu_no_change_when_no_hacks_present", "test_xpu_strips_multiple_hacks",
):
    SYMBOL_DESTINATIONS[("tests/test_autopatch.py", f"TestAutoPatchCudaHacksXPU.{name}")] = (
        "tests/test_autopatch.py", "test_cuda_hack_compatibility",
    )


for destination, symbols in {
    "test_platform_choices_and_default_follow_registry": (
        "TestGetPlatformChoices.test_get_platform_choices_contains_cuda_and_xpu",
        "TestGetPlatformChoices.test_get_platform_choices_is_sorted",
        "TestGetPlatformChoices.test_get_platform_choices_matches_platforms_registry",
        "TestDefaultPlatform.test_default_platform_is_cuda",
        "TestDefaultPlatform.test_default_platform_is_valid",
    ),
    "test_platform_config_preserves_device_contract": (
        "TestGetPlatform.test_get_platform_xpu", "TestGetPlatform.test_get_platform_musa",
        "TestPlatformConfigs.test_cuda_device_string",
        "TestPlatformRegistry.test_platform_names_match_keys",
        "TestPlatformRegistry.test_all_platforms_accessible",
        "test_all_platforms_have_consistent_structure", "test_platform_name_equals_device_string",
    ),
    "test_platform_guidance_matches_device_requirements": (
        "TestPlatformConfigs.test_cuda_has_empty_guidance", "TestPlatformConfigs.test_cuda_has_no_hacks_to_strip",
        "TestPlatformConfigs.test_xpu_has_guidance_block", "TestPlatformConfigs.test_xpu_guidance_warns_against_cuda",
        "TestPlatformConfigs.test_xpu_has_kernel_guidance", "TestPlatformConfigs.test_xpu_has_cuda_hacks_to_strip",
    ),
    "test_platform_lookup_rejects_invalid_names_and_lists_choices": (
        "TestGetPlatform.test_get_platform_invalid_raises_valueerror",
        "TestGetPlatform.test_get_platform_error_shows_available", "TestGetPlatform.test_get_platform_case_sensitive",
        "TestEdgeCases.test_empty_string_platform_raises", "TestEdgeCases.test_none_platform_raises",
        "TestEdgeCases.test_whitespace_platform_raises", "TestEdgeCases.test_platform_with_extra_whitespace_raises",
    ),
}.items():
    for symbol in symbols:
        SYMBOL_DESTINATIONS[("tests/test_platform_config.py", symbol)] = (
            "tests/test_platform_config.py", destination,
        )



for module in (
    "triton_kernel_agent/manager.py",
    "triton_kernel_agent/verification/coordinator.py",
    "zjlab_agent/verification/parallel_verification.py",
):
    SYMBOL_DESTINATIONS[(module, "worker_process")] = (
        "zjlab_agent/verification/worker_job.py", "execute_verification_job",
    )


for module in ("Fuser/auto_agent.py", "zjlab_agent/fusion/routing.py"):
    SYMBOL_DESTINATIONS[(module, "RouteResult")] = (
        "zjlab_agent/fusion/route_execution.py", "RouteResult",
    )


for package in (
    "triton_kernel_agent/opt_worker_component",
    "zjlab_agent/optimization/components",
):
    module = f"{package}/benchmarking/kernel_subprocess.py"
    SYMBOL_DESTINATIONS[(module, "_run_once")] = (
        "zjlab_agent/optimization/components/benchmarking/kernel_subprocess.py", "_preview_output",
    )
    module = f"{package}/orchestrator/optimization_orchestrator.py"
    for previous, current in (
        ("_generate_optimized_kernel", "request_candidate"),
        ("_verify_and_refine", "verify_candidate"),
    ):
        SYMBOL_DESTINATIONS[(module, f"OptimizationOrchestrator.{previous}")] = (
            "zjlab_agent/optimization/components/orchestrator/round_candidate.py", current,
        )
    SYMBOL_DESTINATIONS[(module, "OptimizationOrchestrator._fallback_reflexion")] = (
        "zjlab_agent/optimization/attempt_records.py", "fallback_reflexion",
    )


for root in ("Fuser", "zjlab_agent/fusion"):
    SYMBOL_DESTINATIONS[(f"{root}/prompting.py", "render_prompt")] = (
        "zjlab_agent/fusion/prompting.py", "FusionPrompt.render",
    )
    SYMBOL_DESTINATIONS[(f"{root}/orchestrator.py", "Orchestrator._make_worker_cfg")] = (
        "zjlab_agent/fusion/config.py", "WorkerConfig.for_run",
    )


for root in ("Fuser", "zjlab_agent/fusion"):
    SYMBOL_DESTINATIONS[(f"{root}/event_adapter.py", "EventAdapter._ensure_client")] = (
        "zjlab_agent/fusion/event_adapter.py", "EventAdapter._responses_client",
    )
    for module in ("dispatch_kernel_agent.py", "stages/dispatch.py"):
        SYMBOL_DESTINATIONS[(f"{root}/{module}", "_synthesize_problem_description")] = (
            "zjlab_agent/fusion/dispatch_problem.py", "render_subgraph_problem",
        )

for root in (
    "triton_kernel_agent/opt_worker_component/searching/strategy",
    "zjlab_agent/optimization/components/searching/strategy",
):
    for module, strategy in (("beam_search", "BeamSearchStrategy"), ("greedy", "GreedyStrategy")):
        SYMBOL_DESTINATIONS[(f"{root}/{module}.py", f"{strategy}.should_terminate")] = (
            "zjlab_agent/optimization/components/searching/strategy/recorded.py",
            "RecordedSearch.should_terminate",
        )

SYMBOL_DESTINATIONS[("zjlab_agent/verification/candidate_validation.py", "_clip_error_text")] = (
    "zjlab_agent/verification/refinement_feedback.py", "_clip_error_text",
)


for directory in ("optimize_01_matvec", "optimize_02_rmsnorm", "optimize_03_max_pooling"):
    source = f"examples/{directory}/test.py"
    SYMBOL_DESTINATIONS[(source, "_extract_model_params")] = (
        "zjlab_agent/example_check.py", "_model_arguments",
    )
    SYMBOL_DESTINATIONS[(source, "test_kernel")] = (
        "zjlab_agent/example_check.py", "verify_example",
    )

for source in (
    "triton_kernel_agent/opt_worker_component/benchmarking/kernel_subprocess.py",
    "zjlab_agent/optimization/components/benchmarking/kernel_subprocess.py",
):
    SYMBOL_DESTINATIONS[(source, "_extract_model_params")] = (
        "zjlab_agent/model_arguments.py", "extract_model_arguments",
    )

for symbol in ("_add_defaults", "_add_weight_aliases", "extract_model_arguments"):
    SYMBOL_DESTINATIONS[("zjlab_agent/optimization/components/benchmarking/kernel_binding.py", symbol)] = (
        "zjlab_agent/model_arguments.py", symbol,
    )

for renamed, original in {
    "_argument_values": ("sample_func",),
    "_ExampleMethods.values": ("SampleClass.add",),
    "_ConfiguredInstance.__init__": ("SampleClassDecorated.__init__",),
    "_OptionsInstance.__init__": ("ClassWithVarKw.__init__",),
    "_configured_options": ("func_with_var_kw",),
    "test_injection_across_functions_and_constructors": (
        "test_config_injectable_all_args_provided", "test_config_injectable_from_yaml",
        "test_config_injectable_partial_override", "test_config_injectable_class_init_no_config",
        "test_config_injectable_class_init", "test_config_injectable_class_init_partial",
    ),
    "test_injection_binds_the_instance_method": ("test_config_injectable_class_method",),
    "test_injection_rejects_missing_required_values": (
        "test_config_injectable_missing_required", "test_config_injectable_missing_required_from_yaml",
    ),
    "test_constructor_injection_preserves_extra_kwargs": (
        "test_var_keyword_no_config", "test_var_keyword_with_config", "test_var_keyword_no_extras",
    ),
    "test_function_injection_preserves_extra_kwargs": (
        "test_var_keyword_function", "test_var_keyword_yaml_extras_forwarded",
        "test_var_keyword_yaml_extras_explicit_override",
    ),
}.items():
    for symbol in original:
        test_module = "tests/test_config_injectable.py"
        SYMBOL_DESTINATIONS[(test_module, symbol)] = (test_module, renamed)


SYMBOL_DESTINATIONS[("examples/optimize_03_max_pooling/input.py", "_compute_out_dim")] = (
    "examples/optimize_03_max_pooling/input.py", "_pool_output_shape",
)


for module, symbol, target in (
    ("scripts/triton_ui.py", "_create_app.update_provider_dropdown", "provider_dropdown_update"),
    ("scripts/kernel_ui.py", "_create_app.update_provider_dropdown", "provider_dropdown_update"),
    ("scripts/fuser_ui.py", "build_interface.update_provider_dropdown", "provider_dropdown_update"),
    ("zjlab_agent/cli/generate_kernels.py", "_create_app.update_provider_dropdown", "provider_dropdown_update"),
    ("zjlab_agent/cli/fusion_ui.py", "build_interface.update_provider_dropdown", "provider_dropdown_update"),
    ("scripts/triton_ui.py", "_create_app.update_api_key_hint", "credential_input_update"),
    ("scripts/kernel_ui.py", "_create_app.update_api_key_hint", "credential_input_update"),
    ("zjlab_agent/cli/generate_kernels.py", "_create_app.update_api_key_hint", "credential_input_update"),
):
    SYMBOL_DESTINATIONS[(module, symbol)] = ("zjlab_agent/cli/model_selection.py", target)

for module in ("scripts/pipeline_ui.py", "zjlab_agent/cli/pipeline_ui.py"):
    SYMBOL_DESTINATIONS[(module, "build_interface.on_run")] = (
        "zjlab_agent/cli/pipeline_ui.py", "build_interface.run_selected_options",
    )

for module, provider in (
    ("anthropic_provider", "AnthropicProvider"), ("openai_provider", "OpenAIProvider"),
    ("grok_provider", "GrokProvider"), ("relay_provider", "RelayProvider"),
):
    SYMBOL_DESTINATIONS[(f"utils/providers/{module}.py", f"{provider}.name")] = (
        "utils/providers/base.py", "ProfiledProvider.name",
    )
for module, provider in (
    ("openai_base", "OpenAICompatibleProvider"), ("grok_provider", "GrokProvider"),
    ("relay_provider", "RelayProvider"),
):
    SYMBOL_DESTINATIONS[(f"utils/providers/{module}.py", f"{provider}.supports_multiple_completions")] = (
        "utils/providers/base.py", "BaseProvider.supports_multiple_completions",
    )
SYMBOL_DESTINATIONS[("utils/providers/sdk_client.py", "SDKProvider.__init__")] = (
    "utils/providers/base.py", "BaseProvider.__init__",
)
for module in (
    "kernel_perf_agent/kernel_opt/roofline/ncu_roofline.py",
    "zjlab_agent/performance/roofline/ncu_roofline.py",
):
    for previous, current in (
        ("_is_using_tensor_cores", "RooflineAnalyzer.analyze"),
        ("_classify_bottleneck", "UtilizationSample.bottleneck"),
    ):
        SYMBOL_DESTINATIONS[(module, f"RooflineAnalyzer.{previous}")] = (
            "zjlab_agent/performance/roofline/ncu_roofline.py", current,
        )
SYMBOL_DESTINATIONS[("zjlab_agent/fusion/stages/compose.py", "_compose_musa")] = (
    "zjlab_agent/fusion/stages/compose.py", "compose",
)

for module in (
    "triton_kernel_agent/platform/nvidia.py",
    "zjlab_agent/platform/nvidia.py",
    "zjlab_agent/platform/worker_pool.py",
):
    SYMBOL_DESTINATIONS[(module, "_nvidia_worker_process")] = (
        "zjlab_agent/platform/optimization_job.py", "execute_optimization_job",
    )

for root in (
    "triton_kernel_agent/opt_worker_component/searching",
    "triton_kernel_agent/optimization/components/searching",
    "zjlab_agent/optimization/components/searching",
):
    SYMBOL_DESTINATIONS[(f"{root}/history/json_db.py", "JSONProgramDatabase.get_top_k")] = (
        "zjlab_agent/optimization/components/searching/history/store.py", "ProgramDatabase.get_top_k",
    )
    for strategy, module in (("BeamSearchStrategy", "beam_search"), ("GreedyStrategy", "greedy")):
        SYMBOL_DESTINATIONS[(f"{root}/strategy/{module}.py", f"{strategy}.handle_worker_failure")] = (
            "zjlab_agent/optimization/components/searching/strategy/strategy.py",
            "SearchStrategy.handle_worker_failure",
        )
    for method in ("initialize", "handle_worker_failure"):
        SYMBOL_DESTINATIONS[(f"{root}/strategy/recorded.py", f"RecordedSearch.{method}")] = (
            "zjlab_agent/optimization/components/searching/strategy/strategy.py",
            f"SearchStrategy.{method}",
        )
for module in ("triton_kernel_agent/platform/noop.py", "zjlab_agent/platform/noop.py"):
    SYMBOL_DESTINATIONS[(module, "NoOpRooflineAnalyzer.reset_history")] = (
        "zjlab_agent/platform/interfaces.py", "RooflineAnalyzerBase.reset_history",
    )
SYMBOL_DESTINATIONS[("zjlab_agent/platform/musa.py", "MusaBenchmarker.benchmark_reference_compiled")] = (
    "zjlab_agent/platform/interfaces.py", "KernelBenchmarker.benchmark_reference_compiled",
)

for module, symbol in (
    ("zjlab_agent/performance/roofline/result_record.py", "RooflineRecord"),
    ("scripts/calibrate_gate_noise.py", "CalibrationRecord"),
    ("scripts/productivity.py", "BucketStats"),
    ("scripts/run_baseline_suite.py", "BaselineCell"),
    ("scripts/run_platform_smoke.py", "SmokeReport"),
    ("zjlab_agent/experience/models.py", "OperatorSignature"),
    ("zjlab_agent/gate_consistency.py", "ConsistencyMatrix"),
    ("zjlab_agent/gate_protocol.py", "GateProtocol"),
    ("triton_kernel_agent/experience/models.py", "OperatorSignature"),
    ("triton_kernel_agent/gate_consistency.py", "ConsistencyMatrix"),
    ("triton_kernel_agent/gate_protocol.py", "GateProtocol"),
):
    SYMBOL_DESTINATIONS[(module, f"{symbol}.to_dict")] = (
        "zjlab_agent/artifacts/files.py", "DataclassSnapshot.to_dict",
    )

_diagnosis = "zjlab_agent/optimization/components/prescribing/bottleneck_analyzer.py"
_diagnostics = "zjlab_agent/platform/diagnostics.py"
for module in (
    "triton_kernel_agent/opt_worker_component/prescribing/bottleneck_analyzer.py",
    _diagnosis,
):
    SYMBOL_DESTINATIONS[(module, "BottleneckAnalyzer.analyze")] = (
        _diagnosis, "BottleneckWorkflow.analyze",
    )
    SYMBOL_DESTINATIONS[(module, "BottleneckAnalyzer._record_exchange")] = (
        _diagnosis, "DiagnosisRequest.save_exchange",
    )
for root in ("triton_kernel_agent", "zjlab_agent"):
    for backend, prefix in (("nvidia", "Nvidia"), ("musa", "Musa")):
        module = f"{root}/platform/{backend}.py"
        SYMBOL_DESTINATIONS[(module, f"{prefix}BottleneckAnalyzer.analyze")] = (
            _diagnosis, "BottleneckWorkflow.analyze",
        )
        SYMBOL_DESTINATIONS[(module, f"{prefix}BottleneckAnalyzer._get_delegate")] = (
            _diagnostics, "PlatformBottleneckAnalyzer._platform_request",
        )
        SYMBOL_DESTINATIONS[(module, f"{prefix}Verifier.__init__")] = (
            "zjlab_agent/platform/initial_verification.py", "InitialKernelVerifier.__post_init__",
        )
SYMBOL_DESTINATIONS[(_diagnostics, "PlatformBottleneckAnalyzer.analyze")] = (
    _diagnosis, "BottleneckWorkflow.analyze",
)
for old in ("_analyzer", "_get_delegate"):
    SYMBOL_DESTINATIONS[(_diagnostics, f"PlatformBottleneckAnalyzer.{old}")] = (
        _diagnostics, "PlatformBottleneckAnalyzer._platform_request",
    )
for method in ("_delegate", "_analyzer", "analyze", "should_stop", "reset_history"):
    target = "_analyzer" if method == "_delegate" else method
    SYMBOL_DESTINATIONS[(_diagnostics, f"UtilizationRooflineAnalyzer.{method}")] = (
        "zjlab_agent/platform/interfaces.py", f"RooflineAnalyzerBase.{target}",
    )
SYMBOL_DESTINATIONS[(
    "zjlab_agent/platform/initial_verification.py", "InitialKernelVerifier.__init__",
)] = ("zjlab_agent/platform/initial_verification.py", "InitialKernelVerifier.__post_init__")

SYMBOL_DESTINATIONS[("zjlab_agent/platform/registry.py", "PlatformRegistry._role_entries")] = (
    "zjlab_agent/platform/registry.py", "PlatformRegistry.list_implementations",
)
SYMBOL_DESTINATIONS[("zjlab_agent/cli/problem_catalog.py", "_read_optional_source")] = (
    "zjlab_agent/artifacts/files.py", "read_optional_source",
)
for root in ("triton_kernel_agent", "zjlab_agent"):
    SYMBOL_DESTINATIONS[(f"{root}/platform/noop.py", "NoOpRAGPrescriber.retrieve")] = (
        "zjlab_agent/platform/interfaces.py", "RAGPrescriberBase.retrieve",
    )

for module in (
    "triton_kernel_agent/opt_worker_component/prescribing/RAG_based_prescriber.py",
    "zjlab_agent/optimization/components/prescribing/RAG_based_prescriber.py",
    "zjlab_agent/optimization/components/prescribing/knowledge_retrieval.py",
):
    SYMBOL_DESTINATIONS[(module, "RAGPrescriber.build_context")] = (
        "zjlab_agent/optimization/components/prescribing/knowledge_retrieval.py",
        "render_knowledge_context",
    )

for module in ("scripts/triton_ui.py", "scripts/kernel_ui.py", "zjlab_agent/cli/generate_kernels.py"):
    SYMBOL_DESTINATIONS[(module, "load_kernelbench_problem_map")] = (
        "zjlab_agent/cli/problem_catalog.py", "named_kernelbench_problems",
    )

for module, provider in (("openai_provider", "OpenAIProvider"), ("grok_provider", "GrokProvider")):
    SYMBOL_DESTINATIONS[(f"utils/providers/{module}.py", f"{provider}.__init__")] = (
        "utils/providers/openai_base.py", "EnvironmentOpenAIProvider.__init__",
    )
SYMBOL_DESTINATIONS[("utils/providers/grok_provider.py", "GrokProvider.get_max_tokens_limit")] = (
    "utils/providers/base.py", "BaseProvider.get_max_tokens_limit",
)
SYMBOL_DESTINATIONS[(
    "zjlab_agent/optimization/components/searching/strategy/beam_search.py",
    "BeamSearchStrategy._dispatch",
)] = ("zjlab_agent/optimization/components/searching/strategy/beam_dispatch.py", "BeamExpansion._dispatch")

for root in (
    "triton_kernel_agent/opt_worker_component/searching",
    "triton_kernel_agent/optimization/components/searching",
    "zjlab_agent/optimization/components/searching",
):
    for original, current in (
        ("add_program", "insert"),
        ("get_program", "get_program"),
        ("get_all", "get_all"),
        ("sample_inspirations", "sample_inspirations"),
        ("count", "count"),
    ):
        SYMBOL_DESTINATIONS[(f"{root}/history/json_db.py", f"JSONProgramDatabase.{original}")] = (
            "zjlab_agent/optimization/components/searching/history/store.py",
            f"ProgramIndex.{current}",
        )
    SYMBOL_DESTINATIONS[(f"{root}/history/store.py", "ProgramIndex.lookup")] = (
        "zjlab_agent/optimization/components/searching/history/store.py", "ProgramIndex.get_program",
    )

for module in ("triton_kernel_agent/platform/noop.py", "zjlab_agent/platform/noop.py"):
    for method in ("analyze", "should_stop"):
        SYMBOL_DESTINATIONS[(module, f"NoOpRooflineAnalyzer.{method}")] = (
            "zjlab_agent/platform/interfaces.py", f"RooflineAnalyzerBase.{method}",
        )

for method in ("removes_unavailable", "keeps_available"):
    SYMBOL_DESTINATIONS[(
        "tests/fuser/test_auto_agent_cache.py",
        f"TestValidateCfgModels.test_validate_cfg_models_{method}",
    )] = ("tests/fuser/test_auto_agent_cache.py", "test_route_model_readiness")

for module in ("scripts/fuser_ui.py", "zjlab_agent/cli/fusion_ui.py"):
    SYMBOL_DESTINATIONS[(module, "build_interface.generate")] = (
        "zjlab_agent/cli/fusion_ui.py", "FuserAgentUI.generate",
    )

SYMBOL_DESTINATIONS[("zjlab_agent/targets/devices.py", "PlatformTarget.platform_config")] = (
    "zjlab_agent/targets/devices.py", "get_platform",
)
for package in (
    "triton_kernel_agent/opt_worker_component",
    "triton_kernel_agent/optimization/components",
    "zjlab_agent/optimization/components",
):
    path = f"{package}/searching/history/store.py"
    for operation in ("save", "load"):
        SYMBOL_DESTINATIONS[(path, f"ProgramDatabase.{operation}")] = (
            "zjlab_agent/optimization/components/searching/history/store.py",
            "_volatile_snapshot",
        )

for module in ("triton_kernel_agent/platform/noop.py", "zjlab_agent/platform/noop.py"):
    SYMBOL_DESTINATIONS[(module, "NoOpBottleneckAnalyzer.analyze")] = (
        "zjlab_agent/platform/noop.py", "NoOpBottleneckAnalyzer._unavailable_diagnosis",
    )

for filename, operation in (
    ("matadd.py", "add"), ("matadd_perst.py", "add"),
    ("matadd_tma_device.py", "add"), ("matadd_tma_host.py", "add"),
    ("matmul.py", "matmul"), ("matmul_sw.py", "matmul"), ("matmul_tma_host.py", "matmul"),
):
    for root in ("kernel_perf_agent/kernel_opt/database/code_samples", "zjlab_agent/performance/database/code_samples"):
        SYMBOL_DESTINATIONS[(f"{root}/{filename}", f"{operation}.grid")] = (
            f"zjlab_agent/performance/database/code_samples/{filename}", operation,
        )

for root in ("kernel_perf_agent/kernel_opt/database/code_samples", "zjlab_agent/performance/database/code_samples"):
    SYMBOL_DESTINATIONS[(f"{root}/matadd_tma_device.py", "add.alloc_fn")] = (
        "zjlab_agent/performance/database/code_samples/matadd_tma_device.py",
        "_descriptor_allocator.allocate_bytes",
    )

for prefix in (
    "triton_kernel_agent/opt_worker_component",
    "triton_kernel_agent/optimization/components",
    "zjlab_agent/optimization/components",
):
    for file, strategy in (("greedy", "GreedyStrategy"), ("beam_search", "BeamSearchStrategy")):
        SYMBOL_DESTINATIONS[(f"{prefix}/searching/strategy/{file}.py", f"{strategy}.get_best_program")] = (
            "zjlab_agent/optimization/components/searching/strategy/recorded.py",
            "RecordedSearch.get_best_program",
        )

PATH_RENAMES = {
    f"{OINK_BENCHMARKS}/bench_utils.py": f"{DEFERRED_OINK_BENCHMARKS}/measurement.py",
    f"{DEFERRED_OINK_BENCHMARKS}/bench_utils.py": f"{DEFERRED_OINK_BENCHMARKS}/measurement.py",
    "oink/": "deferred/blackwell/oink/",
    "triton_kernel_agent/kernel_backend.py": "zjlab_agent/targets/backends.py",
    "zjlab_agent/prompt_manager.py": "zjlab_agent/prompts/manager.py",
    "zjlab_agent/prompt_context.py": "zjlab_agent/prompts/context.py",
    "zjlab_agent/prompt_templates.py": "zjlab_agent/prompts/catalog.py",
    "zjlab_agent/musa_knowledge.py": "zjlab_agent/prompts/knowledge.py",
    "triton_kernel_agent/prompt_manager.py": "zjlab_agent/prompts/manager.py",
    "triton_kernel_agent/prompt_context.py": "zjlab_agent/prompts/context.py",
    "triton_kernel_agent/prompt_templates.py": "zjlab_agent/prompts/catalog.py",
    "triton_kernel_agent/musa_knowledge.py": "zjlab_agent/prompts/knowledge.py",
    "zjlab_agent/backend_registry.py": "zjlab_agent/targets/backends.py",
    "zjlab_agent/platform_config.py": "zjlab_agent/targets/devices.py",
    "zjlab_agent/torch_platform.py": "zjlab_agent/targets/torch_runtime.py",
    "zjlab_agent/config_options.py": "zjlab_agent/targets/options.py",
    "triton_kernel_agent/backend_registry.py": "zjlab_agent/targets/backends.py",
    "triton_kernel_agent/platform_config.py": "zjlab_agent/targets/devices.py",
    "triton_kernel_agent/torch_platform.py": "zjlab_agent/targets/torch_runtime.py",
    "triton_kernel_agent/config_options.py": "zjlab_agent/targets/options.py",
    "triton_kernel_agent/generation/pipeline.py": "zjlab_agent/generation/kernel_generation.py",
    "triton_kernel_agent/verification/coordinator.py": "zjlab_agent/verification/parallel_verification.py",
    "triton_kernel_agent/verification/worker.py": "zjlab_agent/verification/candidate_validation.py",
    "triton_kernel_agent/optimization/session.py": "zjlab_agent/optimization/search_session.py",
    "triton_kernel_agent/optimization/candidate_worker.py": "zjlab_agent/optimization/candidate_evaluation.py",
    "triton_kernel_agent/opt_worker_component/searching/ptx_fingerprint.py": "zjlab_agent/optimization/components/searching/kernel_identity.py",
    "zjlab_agent/optimization/components/searching/ptx_fingerprint.py": "zjlab_agent/optimization/components/searching/kernel_identity.py",
    "triton_kernel_agent/opt_worker_component/prescribing/RAG_based_prescriber.py": "zjlab_agent/optimization/components/prescribing/knowledge_retrieval.py",
    "zjlab_agent/optimization/components/prescribing/RAG_based_prescriber.py": "zjlab_agent/optimization/components/prescribing/knowledge_retrieval.py",
    "triton_kernel_agent/opt_worker_component/": "zjlab_agent/optimization/components/",
    "triton_kernel_agent/": "zjlab_agent/",
    "kernel_perf_agent/kernel_opt/": "zjlab_agent/performance/",
    "kernel_perf_agent/": "zjlab_agent/performance/",
    "Fuser/auto_agent.py": "zjlab_agent/fusion/routing.py",
    "Fuser/paths.py": "zjlab_agent/fusion/run_workspace.py",
    "zjlab_agent/fusion/paths.py": "zjlab_agent/fusion/run_workspace.py",
    "Fuser/runner_util.py": "zjlab_agent/fusion/candidate_process.py",
    "zjlab_agent/fusion/runner_util.py": "zjlab_agent/fusion/candidate_process.py",
    "Fuser/code_extractor.py": "zjlab_agent/llm_output/composition_code.py",
    "zjlab_agent/fusion/code_extractor.py": "zjlab_agent/llm_output/composition_code.py",
    "Fuser/": "zjlab_agent/fusion/",
    "scripts/triton_ui.py": "zjlab_agent/cli/generate_kernels.py",
    "scripts/kernel_ui.py": "zjlab_agent/cli/generate_kernels.py",
    "scripts/fuser_ui.py": "zjlab_agent/cli/fusion_ui.py",
    "scripts/optimization_ui.py": "zjlab_agent/cli/optimize_kernels.py",
    "scripts/list_models.py": "zjlab_agent/cli/models.py",
    "scripts/pipeline_ui.py": "zjlab_agent/cli/pipeline_ui.py",
}
LAYOUT_RENAMES = {
    "zjlab_agent/optimization/components/searching/legacy_attempts.py": "zjlab_agent/optimization/search/legacy/attempts.py",
    "zjlab_agent/optimization/components/searching/sampling/": "zjlab_agent/optimization/search/legacy/sampling/",
    "zjlab_agent/optimization/components/searching/mutation/": "zjlab_agent/optimization/search/legacy/mutation/",
    "zjlab_agent/optimization/components/searching/history/": "zjlab_agent/optimization/search/archive/",
    "zjlab_agent/optimization/components/searching/strategy/": "zjlab_agent/optimization/search/policies/",
    "zjlab_agent/optimization/components/searching/": "zjlab_agent/optimization/search/",
    "zjlab_agent/optimization/components/orchestrator/": "zjlab_agent/optimization/execution/",
    "zjlab_agent/optimization/components/benchmarking/": "zjlab_agent/measurement/benchmark/",
    "zjlab_agent/optimization/components/profiling/": "zjlab_agent/measurement/ncu/",
    "zjlab_agent/optimization/components/prescribing/": "zjlab_agent/diagnostics/advice/",
    "zjlab_agent/optimization/components/README.md": "zjlab_agent/optimization/README.md",
    "zjlab_agent/performance/database/code_samples/": "zjlab_agent/knowledge/triton_examples/",
    "zjlab_agent/performance/database/docs/": "zjlab_agent/knowledge/references/",
    "zjlab_agent/performance/database/": "zjlab_agent/knowledge/graph/",
    "zjlab_agent/performance/diagnose_prompt/": "zjlab_agent/diagnostics/signals/",
    "zjlab_agent/performance/roofline/": "zjlab_agent/diagnostics/roofline/",
    "zjlab_agent/performance/profiler/": "zjlab_agent/measurement/counters/",
    "zjlab_agent/performance/README.md": "zjlab_agent/diagnostics/README.md",
}
ALIASES = {old: new for old, new in MOVED.items() if old.endswith(".py")}
IDENTIFIERS = {"TritonKernelAgent": "KernelGenerationAgent"}
REGISTRY_OLD = "triton_kernel_agent/kernel_backend.py"


def apply_path_renames(path, renames):
    for old, new in renames.items():
        if path == old or (old.endswith("/") and path.startswith(old)):
            return new + path[len(old):]
    return path


def canonical_path(path):
    path = apply_path_renames(MOVED.get(path, path), PATH_RENAMES)
    return apply_path_renames(path, LAYOUT_RENAMES)


def canonical_module(module):
    path = module.replace(".", "/")
    mapped = canonical_path(path + ".py")
    if mapped != path + ".py":
        return mapped.removesuffix(".py").replace("/", ".")
    mapped = canonical_path(path + "/")
    return mapped.rstrip("/").replace("/", ".")


class CanonicalImports(ast.NodeTransformer):
    def __init__(self, path):
        self.package = Path(path).parent.parts

    def visit_Import(self, node):
        for alias in node.names:
            alias.name = canonical_module(alias.name)
        return self.generic_visit(node)

    def visit_ImportFrom(self, node):
        module = node.module or ""
        if node.level:
            parent_depth = len(self.package) - (node.level - 1)
            target = list(self.package[:parent_depth])
            if module:
                target.append(module)
            module = ".".join(target)
        node.level = 0
        node.module = canonical_module(module)
        for alias in node.names:
            alias.name = IDENTIFIERS.get(alias.name, alias.name)
        return self.generic_visit(node)

    def visit_Name(self, node):
        node.id = IDENTIFIERS.get(node.id, node.id)
        return node

    def visit_Attribute(self, node):
        node.attr = IDENTIFIERS.get(node.attr, node.attr)
        return self.generic_visit(node)

    def visit_ClassDef(self, node):
        node.name = IDENTIFIERS.get(node.name, node.name)
        return self.generic_visit(node)


def sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def ast_sha(node: ast.AST) -> str:
    return sha(ast.dump(node).encode())


def remove_docstrings(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node, clean=False) is not None:
                node.body.pop(0)


@dataclass
class Definition:
    digest: str
    line: int
    end_line: int
    source: str

    def tokens(self) -> list[tuple[int, str]]:
        return [
            (token.type, token.string)
            for token in tokenize.generate_tokens(io.StringIO(self.source).readline)
            if token.type not in {
                tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER,
                tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT,
            }
        ]


@dataclass
class File:
    raw: str
    normalized: str = ""
    error: str = ""
    definitions: dict[str, Definition] = field(default_factory=dict)


def scan(base: Path, names) -> dict[str, File]:
    result = {}
    for name in sorted(names):
        content = (base / name).read_bytes()
        info = result[name] = File(sha(content))
        if not name.endswith(".py"):
            continue
        try:
            tree = ast.parse(content, filename=name)
        except (SyntaxError, UnicodeError) as error:
            info.error = str(error)
            continue
        remove_docstrings(tree)
        CanonicalImports(name).visit(tree)
        info.normalized = ast_sha(tree)

        class Definitions(ast.NodeVisitor):
            def __init__(self):
                self.scope = []
                self.occurrences = collections.Counter()

            def visit_ClassDef(self, node):
                self.scope.append(node.name)
                self.generic_visit(node)
                self.scope.pop()

            def visit_FunctionDef(self, node):
                qualified = ".".join((*self.scope, node.name))
                self.occurrences[qualified] += 1
                number = self.occurrences[qualified]
                key = qualified if number == 1 else f"{qualified}#{number}"
                info.definitions[key] = Definition(
                    ast_sha(node), node.lineno, node.end_lineno, ast.unparse(node)
                )
                self.scope.append(node.name)
                self.generic_visit(node)
                self.scope.pop()

            visit_AsyncFunctionDef = visit_FunctionDef

        Definitions().visit(tree)
    return result


def names_under(base):
    """List source snapshots without transient pytest or setuptools products."""
    names = []
    caches = {"__pycache__", ".pytest_cache", ".git"}
    for directory, subdirectories, filenames in os.walk(base):
        folder = Path(directory)
        packaging_project = folder == base or (folder / "pyproject.toml").is_file()
        subdirectories[:] = [
            name for name in subdirectories
            if name not in caches and not name.endswith(".egg-info")
            and not (packaging_project and name in {"build", "dist"})
        ]
        for filename in filenames:
            if folder == base and filename in {"pytest.log", "audit.log"}:
                continue
            path = folder / filename
            if path.is_file():
                names.append(path.relative_to(base).as_posix())
    return sorted(names)


def index_by(files, key):
    indices = collections.defaultdict(list)
    for name, item in files.items():
        value = key(item)
        if value:
            indices[value].append(name)
    return indices


def matched_path(name, info, base, current, raw_map, ast_map):
    physical_path = apply_path_renames(name, LAYOUT_RENAMES)
    if not info.definitions and physical_path != name and physical_path in current:
        return physical_path
    if name in ALIASES and ALIASES[name] in base and not info.definitions:
        return ""
    moved = canonical_path(name)
    if moved in current:
        return moved
    if name in current:
        return name
    exact = raw_map[info.raw] or ast_map[info.normalized]
    return exact[0] if exact else ""


def compare(baseline, base, current, file_writer, code_writer):
    raw_map = index_by(current, lambda file: file.raw)
    ast_map = index_by(current, lambda file: file.normalized)
    definition_index = collections.defaultdict(list)
    for path, info in current.items():
        for name, definition in info.definitions.items():
            definition_index[definition.digest].append((path, name, definition))

    paired_paths = set()
    totals = collections.Counter()
    groups = collections.defaultdict(collections.Counter)
    symbols_used = set()
    for path, file in base.items():
        other_path = matched_path(path, file, base, current, raw_map, ast_map)
        other = current.get(other_path)
        group = groups[path.split("/")[0]]
        for counts in (totals, group):
            counts["base_files"] += 1
            counts["same_path"] += path in current
        if other is None:
            status = "removed"
        elif file.raw == other.raw:
            status = "byte_equal"
        elif file.normalized and file.normalized == other.normalized:
            status = "ast_equal"
        else:
            status = "changed"
        for counts in (totals, group):
            counts[status] += 1
        if other:
            paired_paths.add(other_path)
        if file.normalized:
            for counts in (totals, group):
                counts["python_base"] += 1
                counts["python_exact_file"] += status in {"byte_equal", "ast_equal"}
        if file.error or (other and other.error):
            totals["parse_diagnostics"] += 1

        file_writer.writerow([
            baseline, path, other_path, status,
            "yes" if path in current else "",
            len(file.definitions), len(other.definitions) if other else 0,
            file.raw, other.raw if other else "",
            file.normalized, other.normalized if other else "",
            " | ".join(raw_map[file.raw]),
            " | ".join(ast_map[file.normalized]),
            file.error or (other.error if other else ""),
        ])
        for name, definition in file.definitions.items():
            match_path, match_name = SYMBOL_DESTINATIONS.get((path, name), (other_path, name))
            match_path = canonical_path(match_path)
            match_file = current.get(match_path)
            match = match_file.definitions.get(match_name) if match_file else None
            if match is None and other_path == "zjlab_agent/fusion/routing.py":
                destination = "zjlab_agent/fusion/problem_analysis.py"
                relocated = current.get(destination, File("")).definitions.get(
                    "_qualified_name" if name.endswith("_dotted_name") else name
                )
                if relocated:
                    match_path, match = destination, relocated
                    if name.endswith("_dotted_name"):
                        match_name = "_qualified_name"
            if match is None and other_path == "zjlab_agent/fusion/stages/extract.py":
                destination = "zjlab_agent/fusion/subgraph_specs.py"
                relocated = current.get(destination, File("")).definitions.get(name)
                if relocated:
                    match_path, match = destination, relocated
            if match is None and other_path == "zjlab_agent/measurement/benchmark/timing.py":
                destination = "zjlab_agent/measurement/benchmark/workload.py"
                relocated = current.get(destination, File("")).definitions.get(name)
                if relocated:
                    match_path, match = destination, relocated
            if match is None and other_path == "zjlab_agent/platform/nvidia.py":
                destination = "zjlab_agent/platform/worker_pool.py"
                pool_symbols = current[destination].definitions if destination in current else {}
                pool_name = name.replace("NvidiaWorkerRunner.", "OptimizationWorkerPool.", 1)
                if relocated := pool_symbols.get(pool_name):
                    match_path, match_name, match = destination, pool_name, relocated
            if match is None and path == REGISTRY_OLD:
                for candidate in (
                    "zjlab_agent/artifacts/bundles.py",
                    "zjlab_agent/artifacts/native_validation.py",
                ):
                    relocated = current.get(candidate, File("")).definitions.get(match_name)
                    if relocated:
                        match_path, match = candidate, relocated
                        break
            exact = definition_index[definition.digest]
            if (not match or match.digest != definition.digest) and exact:
                match_path, match_name, match = next(
                    (row for row in exact if row[0] == other_path), exact[0]
                )
            if match:
                symbols_used.add((match_path, match_name))
                if definition.digest == match.digest:
                    change, ratio = "ast_equal", 1.0
                else:
                    change = "changed"
                    ratio = difflib.SequenceMatcher(
                        None, definition.tokens(), match.tokens()
                    ).ratio()
            else:
                change, ratio = "unmatched", None
                match_path = match_name = ""
            for counts in (totals, group):
                counts["python_symbols"] += 1
                counts["symbol_" + change] += 1
            code_writer.writerow([
                baseline, path, name, definition.line, definition.end_line,
                match_path, match_name, match.line if match else "",
                match.end_line if match else "",
                change, f"{ratio:.6f}" if ratio is not None else "",
                definition.digest, match.digest if match else "",
                " | ".join(f"{p}:{n}" for p, n, _ in exact),
            ])

    for path in sorted(current.keys() - paired_paths):
        info = current[path]
        status = (
            "compatibility_entry"
            if path in MOVED and path.endswith(".py") and not info.definitions
            else "added"
        )
        file_writer.writerow([
            baseline, "", path, status, "", 0, len(info.definitions), "",
            info.raw, "", info.normalized, "", "", info.error,
        ])
        totals[status] += 1
    for path, file in current.items():
        for name, definition in file.definitions.items():
            if (path, name) not in symbols_used:
                code_writer.writerow([
                    baseline, "", "", "", "", path, name, definition.line,
                    definition.end_line, "added_or_unmatched_current", "", "",
                    definition.digest, "",
                ])
    print(baseline, "total", dict(totals), flush=True)
    for group in ("Fuser", "triton_kernel_agent", "kernel_perf_agent", "oink"):
        print(baseline, group, dict(groups[group]), flush=True)


FILE_COLUMNS = (
    "baseline", "baseline_path", "current_path", "status", "legacy_path_present",
    "baseline_python_definitions", "current_python_definitions",
    "baseline_sha256", "current_sha256", "baseline_ast_sha256",
    "current_ast_sha256", "all_exact_content_paths", "all_exact_ast_paths", "parse_diagnostic",
)
CODE_COLUMNS = (
    "baseline", "baseline_path", "baseline_symbol", "baseline_start", "baseline_end",
    "current_path", "current_symbol", "current_start", "current_end", "status",
    "normalized_token_similarity", "baseline_ast_sha256", "current_ast_sha256",
    "all_exact_current_symbols",
)


def audit(root: Path, output: Path, baselines: list[tuple[str, Path]]) -> None:
    listed = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
    ).decode().split("\0")
    current_paths = {name for name in listed if name and (root / name).is_file()}
    current = scan(root, current_paths)
    output.mkdir(parents=True, exist_ok=True)
    file_name = "kernelagent-refactor-files.tsv"
    code_name = "kernelagent-refactor-code.tsv"
    with TemporaryDirectory(prefix=".refactor-audit-", dir=output) as scratch:
        staging = Path(scratch)
        with (
            (staging / file_name).open("w", newline="", encoding="utf-8") as file_tsv,
            (staging / code_name).open("w", newline="", encoding="utf-8") as code_tsv,
        ):
            files = csv.writer(file_tsv, dialect="excel-tab")
            definitions = csv.writer(code_tsv, dialect="excel-tab")
            files.writerow(FILE_COLUMNS)
            definitions.writerow(CODE_COLUMNS)
            for name, baseline in baselines:
                if (baseline / ".git").exists():
                    tracked = subprocess.check_output(
                        ["git", "ls-files", "-z"], cwd=baseline,
                    ).decode().split("\0")
                    paths = [path for path in tracked if path and (baseline / path).is_file()]
                else:
                    paths = names_under(baseline)
                compare(name, scan(baseline, paths), current, files, definitions)
        for name in (file_name, code_name):
            (staging / name).replace(output / name)
    print("Current files:", len(current))


def _baseline(value: str) -> tuple[str, Path]:
    name, separator, directory = value.partition("=")
    if not separator or not name or not directory or not Path(directory).is_dir():
        raise argparse.ArgumentTypeError("Expected NAME=PATH with a readable baseline tree")
    return name, Path(directory).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--baseline", type=_baseline, required=True, action="append")
    options = parser.parse_args()
    if len({name for name, _ in options.baseline}) != len(options.baseline):
        parser.error("Baseline names must be unique")
    project = options.project.resolve()
    audit(project, options.output_dir or project.parent, options.baseline)


if __name__ == "__main__":
    main()
