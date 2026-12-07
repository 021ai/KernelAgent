# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0

"""Generation backends and supported device combinations."""

from dataclasses import dataclass

from .options import ConfigOptions
from .devices import PlatformConfig, get_platform

from ..artifacts.bundles import KernelBundle as KernelBundle
from ..artifacts.bundles import MUSA_SOURCE_FILES
from ..artifacts.bundles import extract_kernel_bundle as extract_kernel_bundle
from ..artifacts.native_validation import (
    collect_template_instantiation_arities as collect_template_instantiation_arities,
    validate_musa_bundle_semantics as validate_musa_bundle_semantics,
    validate_template_instantiations as validate_template_instantiations,
)

DEFAULT_KERNEL_BACKEND = "triton"


@dataclass(frozen=True)
class KernelBackendConfig:
    name: str
    display_name: str
    generation_template: str
    refinement_template: str
    guidelines_template: str
    optimization_template: str
    supported_platforms: tuple[str, ...]
    required_files: tuple[str, ...] = ("kernel.py",)
    verification_timeout_s: int = 30
    test_generation_template: str = "test_generation.j2"

    def supports_platform(self, platform_name: str) -> bool:
        return platform_name in self.supported_platforms


BACKENDS: dict[str, KernelBackendConfig] = {
    "triton": KernelBackendConfig(
        name="triton",
        display_name="Triton",
        generation_template="kernel_generation.j2",
        refinement_template="kernel_refinement.j2",
        guidelines_template="triton_guidelines.j2",
        optimization_template="kernel_optimization.j2",
        supported_platforms=("cuda", "musa", "xpu"),
    ),
    "musa": KernelBackendConfig(
        name="musa",
        display_name="MUSA",
        generation_template="musa_kernel_generation.j2",
        refinement_template="musa_kernel_refinement.j2",
        guidelines_template="musa_guidelines.j2",
        optimization_template="musa_kernel_optimization.j2",
        supported_platforms=("musa",),
        test_generation_template="musa_test_generation.j2",
        required_files=MUSA_SOURCE_FILES,
        verification_timeout_s=180,
    ),
}


def get_kernel_backend(name: str) -> KernelBackendConfig:
    return ConfigOptions.require(BACKENDS, name, label="kernel backend", display_name=repr(name))


def get_kernel_backend_choices() -> list[str]:
    return ConfigOptions.names(BACKENDS)


def require_kernel_platform(
    backend: KernelBackendConfig, platform_name: str, *, backend_label: str | None = None,
) -> None:
    if not backend.supports_platform(platform_name):
        label = backend_label or f"Backend {backend.name!r}"
        raise ValueError(f"{label} does not support platform {platform_name!r}")


def resolve_kernel_target(target_platform: str, kernel_backend: str) -> tuple[PlatformConfig, KernelBackendConfig]:
    platform = get_platform(target_platform)
    backend = get_kernel_backend(kernel_backend)
    require_kernel_platform(backend, platform.name, backend_label=f"Kernel backend {backend.name!r}")
    return platform, backend
