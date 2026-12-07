# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0

"""Check native launchers and Python bindings before the compile step."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping

from .bundles import KernelBundle, extract_kernel_bundle

if TYPE_CHECKING:
    from zjlab_agent.targets.backends import KernelBackendConfig


_MUSA_DISPATCH_DTYPES = {
    "AT_DISPATCH_FLOATING_TYPES": {"float", "double"},
    "AT_DISPATCH_FLOATING_TYPES_AND2": {"float", "double"},
    "AT_DISPATCH_FLOATING_TYPES_AND_HALF": {"float", "double", "half"},
}
_INSTANTIATION_RE = re.compile(
    r"template[ \t]+void[ \t]+([A-Za-z_][\w:]*)[ \t]*<[ \t]*(float|double|half)[ \t]*>"
)


def _dispatch_dtypes(binding_cpp: str) -> set[str]:
    """Dtypes reached by the AT_DISPATCH macro(s) used in binding.cpp."""
    found: set[str] = set()
    for macro, dtypes in _MUSA_DISPATCH_DTYPES.items():
        # Skip *_AND2/_AND_HALF matches when only the bare macro appears.
        if re.search(rf"\b{macro}\b", binding_cpp):
            found |= dtypes
    return found


# Builtin identifiers that MUSA/CUDA kernels may use, permitted only inside a
# ``__global__`` kernel body (never in a host ``launch_*`` wrapper).
_MUSA_DEVICE_BUILTIN_TOKENS = (
    "blockIdx.", "blockDim.", "gridDim.", "threadIdx.",
)
_EXTENSION_NAME_RE = re.compile(r"name[ \t]*=[ \t]*['\"]([^'\"]+)['\"]")
_RELATIVE_IMPORT_RE = re.compile(
    r"^[ \t]*(?:from[ \t]+\.+|import[ \t]+\.)", re.MULTILINE
)


def require_musa_wrapper(bundle: KernelBundle, backend: KernelBackendConfig) -> str:
    """Validate the native bundle and return its Python entry point source."""
    bundle.require(backend)
    wrapper = bundle.files.get("kernel.py", "")
    if "def kernel_function" not in wrapper:
        raise ValueError("kernel.py is missing required kernel_function definition")
    error = validate_musa_bundle_semantics(bundle)
    if error:
        raise ValueError(error)
    return wrapper


def validate_musa_bundle_semantics(bundle: KernelBundle) -> str | None:
    """Cheap *content-semantic* checks for a Native MUSA bundle.

    The structural checks (``require`` + ``def kernel_function`` presence) do
    not catch bundle-glue mistakes that are fatal before or at compile time:

    1. setup.py choosing the CUDA extension toolchain instead of torch_musa.
    2. a MUSAExtension whose module name shadows the kernel.py wrapper (or the
       module the wrapper imports), so ``from kernel import ...`` resolves to
       the compiled ``.so`` instead of the wrapper.
    3. a relative import in kernel.py, which fails when a bundle is run as a
       top-level script.
    4. MUSA/CUDA device builtins (``blockIdx.`` etc.) appearing inside host
       ``launch_*`` functions rather than a ``__global__`` kernel body.

    Returns ``None`` when the bundle looks semantically sound, otherwise a
    human-readable reason describing the defect so the existing "repair the
    complete format" flow can feed it back to the LLM.
    """
    setup_py = bundle.files.get("setup.py", "")
    kernel_py = bundle.files.get("kernel.py", "")
    binding_cpp = bundle.files.get("binding.cpp", "")
    kernel_mu = bundle.files.get("kernel.mu", "")

    # 1. Toolchain: native MUSA bundles must build with torch_musa.
    if "torch.utils.cpp_extension" in setup_py or "cpp_extension import" in setup_py:
        return (
            "setup.py uses the CUDA extension toolchain "
            "(torch.utils.cpp_extension) instead of "
            "torch_musa.utils.musa_extension.{MUSAExtension, BuildExtension}; "
            "mcc refuses kernel.mu files otherwise"
        )
    if "torch_musa.utils.musa_extension" not in setup_py:
        return (
            "setup.py must import torch_musa.utils.musa_extension "
            "MUSAExtension/BuildExtension to compile this MUSA bundle"
        )

    # 2. Extension-name shadowing of the kernel.py wrapper.
    # Only ``name == 'kernel'`` is genuinely fatal: the compiled extension is a
    # module named ``kernel`` that shadows the wrapper *file* ``kernel.py``, so
    # ``from kernel import kernel_function`` resolves to the extension (which
    # does not export ``kernel_function``) instead of the Python wrapper. An
    # extension whose name matches a module the wrapper imports is the normal,
    # correct contract (the wrapper calls extension entry points), so it is
    # deliberately NOT flagged here.
    setup_names = set(_EXTENSION_NAME_RE.findall(setup_py))
    for ext_name in setup_names:
        if ext_name == "kernel":
            return (
                f"setup.py MUSAExtension name='kernel' shadows the kernel.py "
                f"wrapper module: the built extension shadows kernel.py, so "
                f"'from kernel import kernel_function' resolves to the compiled "
                f"extension (which does not export kernel_function) instead of "
                f"the wrapper"
            )

    # 3. Relative imports cannot work when a bundle runs as a top-level script.
    if _RELATIVE_IMPORT_RE.search(kernel_py):
        return (
            "kernel.py uses a relative import (from . import ...), which fails "
            "because the bundle runs as a top-level script with no parent "
            "package; use an absolute import instead"
        )

    # 4. Device builtins belong inside a __global__ kernel body, not host glue.
    # Scope is tracked with true brace depth: a kernel body opens at the first
    # "{" seen at or after its "__global__" marker and closes only when that
    # same braces level is closed. Inner blocks (for/if) merely change the
    # running depth. The previous implementation treated every line starting
    # with "}" as a possible kernel exit, so any builtin referenced after the
    # first inner block of a __global__ kernel (the standard shared-memory
    # reduction pattern) was falsely rejected as host code.
    for source, filename in ((binding_cpp, "binding.cpp"), (kernel_mu, "kernel.mu")):
        pending_global = False  # saw "__global__", waiting for its body "{"
        global_base = None      # brace depth where the current kernel body lives
        depth = 0               # running open-brace depth
        for lineno, line in enumerate(source.splitlines(), start=1):
            if global_base is None and not pending_global and "__global__" in line:
                pending_global = True
            opens = line.count("{")
            closes = line.count("}")
            if pending_global and opens:
                # The first scope opened at/after a __global__ marker is the body.
                global_base = depth + 1
                pending_global = False
            depth += opens - closes
            if global_base is not None and depth < global_base:
                global_base = None  # the kernel body closed on this line
            if global_base is None and any(
                tok in line for tok in _MUSA_DEVICE_BUILTIN_TOKENS
            ):
                offending = next(tok for tok in _MUSA_DEVICE_BUILTIN_TOKENS if tok in line)
                return (
                    f"{filename}:{lineno}: MUSA/CUDA device builtin "
                    f"({offending.rstrip('.')}) appears outside any __global__ "
                    f"kernel body (e.g. in host launch_* glue); move the "
                    f"computation into a __global__ kernel function"
                )

    # 5. Dispatch dtype set must equal the instantiated dtype set.
    # Observed on conv_transpose1d: binding.cpp used
    # AT_DISPATCH_FLOATING_TYPES (float AND double) while kernel.mu only
    # instantiated <float>, so the module failed at import with
    # "undefined symbol: launch_conv_transpose1d<double>". A "keep the output
    # short by skipping double" instruction used to make this frequent, so the
    # pair is checked here instead of trusted to the prompt.
    dispatch_dtypes = _dispatch_dtypes(binding_cpp)
    launchers = _INSTANTIATION_RE.findall(kernel_mu)
    if dispatch_dtypes and launchers:
        defined = {dtype for _, dtype in launchers}
        missing = sorted(dispatch_dtypes - defined)
        if missing:
            names = ", ".join(sorted({name for name, _ in launchers})[:3]) or "launch_*"
            return (
                f"kernel.mu instantiates no <{'>, <'.join(missing)}> launcher but "
                f"binding.cpp dispatches with AT_DISPATCH_FLOATING_TYPES, which "
                f"reaches {', '.join(sorted(dispatch_dtypes))}. Add the missing "
                f"explicit instantiation(s) for {names} (e.g. "
                f"'template void {names.split(', ')[0]}<{missing[0]}>(') or narrow "
                f"the dispatch to the dtypes kernel.mu instantiates; otherwise the "
                f"module fails at import with 'undefined symbol'."
            )

    return None


# ---------------------------------------------------------------------------
# Explicit template instantiation arity
# ---------------------------------------------------------------------------

_TEMPLATE_DECL_RE = re.compile(
    r"template\s*<([^>]*)>\s*[^;{(]*?\b(\w+)\s*\(([^()]*)\)", re.S)
_TEMPLATE_INSTANTIATION_RE = re.compile(
    r"template\s+(?!<)[^<>;{]*?\b(\w+)\s*<[^<>]*>\s*\(([^()]*)\)\s*;", re.S)
_CONDITIONAL_COMPILATION_RE = re.compile(
    r"^\s*#\s*(?:if|ifdef|ifndef|else|elif)\b", re.M)
_NATIVE_SOURCE_FILES = ("kernel.mu", "binding.cpp")


def _argument_segments(arguments: str) -> Iterator[str]:
    text = arguments.strip()
    if text in ("", "void"):
        return
    depth, start = 0, 0
    for index, char in enumerate(text):
        if char in "<([{":
            depth += 1
        elif char in ">)]}":
            depth -= 1
        elif char == "," and depth == 0:
            yield text[start:index].strip()
            start = index + 1
    yield text[start:].strip()


def _count_cpp_arguments(arguments: str) -> int:
    return sum(1 for _ in _argument_segments(arguments))


# --- A1: helpers building a copy-verbatim expected instantiation line ---
_KNOWN_TYPE_WORDS = {
    "const", "void", "bool", "char", "short", "int", "long", "unsigned",
    "signed", "float", "double", "half", "size_t", "int8_t", "int16_t",
    "int32_t", "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "dim3", "scalar_t", "ptrdiff_t",
}
_INSTANTIATION_DTYPE_RE = re.compile(
    r"template\s+(?!<)[^<>;{]*?\b(\w+)\s*<\s*([A-Za-z_]\w*)\s*>\s*\(([^()]*)\)\s*;", re.S)


def _strip_param_name(param: str) -> str:
    """Drop the trailing parameter identifier, e.g. 'const float* input' -> 'const float*'.

    Conservative: only strips when the trailing word is not a known type keyword,
    so unnamed declarations ('int64_t') and multi-word types ('unsigned long') stay intact.
    """
    param = param.strip()
    stripped = re.sub(r"(?<![A-Za-z0-9_:])\s*([A-Za-z_]\w*)\s*$", "", param, count=1)
    tail = re.search(r"([A-Za-z_]\w*)\s*$", param)
    if not tail or tail.group(1) in _KNOWN_TYPE_WORDS:
        return param
    return stripped.rstrip()


def _expected_instantiation_line(name: str, dtype: str, declared_params: str) -> str | None:
    """Build the exact `template void name<dtype>(...);` line mcc expects (best-effort)."""
    args = []
    for param in filter(None, _argument_segments(declared_params)):
        if "scalar_t" in param:
            param = re.sub(r"\bscalar_t\b", dtype, param)
        elif "..." in param or "=" in param:
            return None  # can't be represented safely -> caller stays fail-open
        args.append(_strip_param_name(param))
    if not args:
        return None
    return f"template void {name}<{dtype}>({', '.join(args)});"


@dataclass(frozen=True)
class _Instantiation:
    filename: str
    source: str
    name: str
    offset: int
    expected: int
    actual: int
    declared_parameters: str


def _read_instantiations(
    payload: str | KernelBundle | Mapping[str, str],
) -> Iterator[_Instantiation]:
    bundle = extract_kernel_bundle(payload) if isinstance(payload, str) else payload
    if isinstance(bundle, KernelBundle):
        files = bundle.files
    elif isinstance(bundle, Mapping):
        files = dict(bundle)
    else:
        return
    for filename in _NATIVE_SOURCE_FILES:
        source = files.get(filename) or ""
        if not source or _CONDITIONAL_COMPILATION_RE.search(source):
            continue
        parameters_by_name: dict[str, str] = {}
        arities: dict[str, set[int]] = {}
        uncertain = set()
        for declaration in _TEMPLATE_DECL_RE.finditer(source):
            template, name, parameters = declaration.groups()
            parameters_by_name.setdefault(name, parameters)
            if not template.strip():
                continue
            if "..." in parameters or "..." in template or "=" in parameters:
                uncertain.add(name)
            else:
                arities.setdefault(name, set()).add(_count_cpp_arguments(parameters))
        trusted = {
            name: next(iter(values))
            for name, values in arities.items()
            if name not in uncertain and len(values) == 1
        }
        for instantiation in _TEMPLATE_INSTANTIATION_RE.finditer(source):
            name, arguments = instantiation.groups()
            if name in trusted:
                yield _Instantiation(
                    filename, source, name, instantiation.start(), trusted[name],
                    _count_cpp_arguments(arguments), parameters_by_name[name],
                )


def _instantiation_hint(entry: _Instantiation) -> str:
    expected = {}
    if entry.declared_parameters:
        for match in _INSTANTIATION_DTYPE_RE.finditer(entry.source):
            name, dtype, _ = match.groups()
            if name == entry.name and dtype in ("float", "double", "half"):
                line = _expected_instantiation_line(name, dtype, entry.declared_parameters)
                if line:
                    expected[line] = None
    if expected:
        return (
            " Copy each expected line below verbatim (only edit the "
            "`template void ...;` lines; do NOT modify the template "
            "declaration): " + " ".join(f"expected: {line}" for line in expected)
        )
    return (
        " Repeat every template parameter in "
        f"the 'template void {entry.name}<...>(...)' line, or delete that line: "
        "the call sites in binding.cpp already instantiate the template."
    )


def validate_template_instantiations(
    kernel_code: str | KernelBundle | Mapping[str, str],
) -> str | None:
    """Report the first trusted template arity mismatch to the repair loop."""
    for entry in _read_instantiations(kernel_code):
        if entry.actual != entry.expected:
            line = entry.source.count("\n", 0, entry.offset) + 1
            return (
                f"{entry.filename}:{line}: explicit instantiation of '{entry.name}' passes "
                f"{entry.actual} arguments but its template declares "
                f"{entry.expected} parameters.{_instantiation_hint(entry)}"
            )
    return None


def collect_template_instantiation_arities(
    kernel_code: str | KernelBundle | Mapping[str, str],
) -> dict[tuple[str, str], tuple[int, ...]]:
    """Collect explicit arities for trusted templates, for tracking repair drift."""
    counts: dict[tuple[str, str], set[int]] = {}
    for entry in _read_instantiations(kernel_code):
        counts.setdefault((entry.filename, entry.name), set()).add(entry.actual)
    return {key: tuple(sorted(values)) for key, values in counts.items()}
