"""R1 regression: the device-builtin scan must ignore comments and literals.

The 1188B end-to-end run rejected two otherwise-valid bundles because a
*comment* mentioned ``blockDim.``::

    // Requires n_vec divisible by 2 * blockDim.

``_MUSA_DEVICE_BUILTIN_TOKENS`` matched the literal substring ``"blockDim."``
(period included) with no comment stripping, so the validator reported
"device builtin appears outside any __global__ kernel body" for a bundle whose
four ``__global__`` kernels and host ``launch_*`` glue were entirely legal.

The fix narrows the scan in two independent ways and relaxes nothing:

* **scan domain** -- comments and string/char literals are blanked out before
  the scan (``_strip_cpp_comments_and_strings``), one space per non-empty line,
  newlines preserved so reported line numbers never drift;
* **match width** -- ``_MUSA_DEVICE_BUILTIN_RE`` anchors on a word boundary and
  keeps the trailing period, which is the discriminator between a device
  builtin member access and the legal host declaration ``dim3 blockDim(...)``.

Every test here is pure CPU string work; no MUSA device is touched.
"""

import pytest

from triton_kernel_agent.kernel_backend import (
    KernelBundle,
    _MUSA_DEVICE_BUILTIN_RE,
    _strip_cpp_comments_and_strings,
    validate_musa_bundle_semantics,
)

# A setup.py that satisfies checks 1-2 (torch_musa toolchain, no name shadowing)
# and a kernel.py that satisfies check 3 (no relative import). Individual tests
# only vary kernel.mu / binding.cpp, which is where check 4 lives.
_VALID_SETUP_PY = """\
from torch_musa.utils.musa_extension import MUSAExtension, BuildExtension
from setuptools import setup

setup(
    name="kernel_ext",
    ext_modules=[
        MUSAExtension(
            name="kernel_ext",
            sources=["binding.cpp", "kernel.mu"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
"""

_VALID_KERNEL_PY = """\
import kernel_ext


def kernel_function(x):
    return kernel_ext.forward(x)
"""


def bundle(kernel_mu: str, binding_cpp: str = "void launch_k();\n") -> KernelBundle:
    """Build a bundle whose only variable parts are kernel.mu and binding.cpp."""
    return KernelBundle(
        {
            "kernel.py": _VALID_KERNEL_PY,
            "binding.cpp": binding_cpp,
            "kernel.mu": kernel_mu,
            "setup.py": _VALID_SETUP_PY,
        }
    )


# ---------------------------------------------------------------------------
# 收窄一: the scan domain excludes comments and literals
# ---------------------------------------------------------------------------


def test_line_comment_mentioning_builtin_is_not_host_glue():
    """R1 regression: the exact ew01 comment that was falsely rejected."""
    kernel_mu = (
        "// Requires n_vec divisible by 2 * blockDim.\n"
        "__global__ void copy_i16_vec2_nocheck(const short* in, short* out) {\n"
        "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    out[i] = in[i];\n"
        "}\n"
    )
    assert validate_musa_bundle_semantics(bundle(kernel_mu)) is None


def test_block_comment_spanning_lines_is_not_host_glue():
    kernel_mu = (
        "/*\n"
        " * This kernel uses blockIdx. and gridDim. internally.\n"
        " */\n"
        "__global__ void k() {}\n"
    )
    assert validate_musa_bundle_semantics(bundle(kernel_mu)) is None


def test_string_literal_mentioning_builtin_is_not_host_glue():
    kernel_mu = (
        "__global__ void k() {}\n"
        'void h() { printf("blockDim. is a device builtin"); }\n'
    )
    assert validate_musa_bundle_semantics(bundle(kernel_mu)) is None


def test_raw_string_literal_mentioning_builtin_is_not_host_glue():
    kernel_mu = (
        "__global__ void k() {}\n"
        'void h() { auto s = R"(blockDim. x)"; }\n'
    )
    assert validate_musa_bundle_semantics(bundle(kernel_mu)) is None


def test_binding_cpp_comment_mentioning_builtin_is_not_host_glue():
    binding_cpp = (
        "// blockDim. is only used inside the kernel, never here\n"
        "void launch_k();\n"
    )
    assert validate_musa_bundle_semantics(
        bundle("__global__ void k() {}\n", binding_cpp)
    ) is None


def test_comment_brace_does_not_pollute_brace_depth():
    """A ``}`` inside a comment must not close the kernel body early."""
    kernel_mu = (
        "__global__ void k() {\n"
        "    // } this brace is a comment, not code\n"
        "    int i = blockDim.x;\n"
        "}\n"
    )
    assert validate_musa_bundle_semantics(bundle(kernel_mu)) is None


# ---------------------------------------------------------------------------
# 收窄二: the match width is a word-initial member access (period kept)
# ---------------------------------------------------------------------------


def test_identifier_internal_false_hit_is_no_longer_rejected():
    """``myblockDim.x`` is a user identifier, not the device builtin."""
    kernel_mu = (
        "__global__ void k() {}\n"
        "void h() { int n = myblockDim.x; }\n"
    )
    assert validate_musa_bundle_semantics(bundle(kernel_mu)) is None


def test_legal_host_dim3_declaration_is_not_a_new_false_positive():
    """``dim3 blockDim(256, 1, 1);`` is legal host code and carries no period."""
    kernel_mu = (
        "__global__ void k() {}\n"
        "void h() { dim3 blockDim(256, 1, 1); }\n"
    )
    assert validate_musa_bundle_semantics(bundle(kernel_mu)) is None


def test_builtin_regex_requires_a_word_boundary_and_a_period():
    assert _MUSA_DEVICE_BUILTIN_RE.search("int i = blockDim.x;") is not None
    assert _MUSA_DEVICE_BUILTIN_RE.search("int i = myblockDim.x;") is None
    assert _MUSA_DEVICE_BUILTIN_RE.search("dim3 blockDim(256, 1, 1);") is None
    assert _MUSA_DEVICE_BUILTIN_RE.search("// blockDim. in a comment") is not None


# ---------------------------------------------------------------------------
# Anti-miss: real host glue is still rejected, and line numbers stay accurate
# ---------------------------------------------------------------------------


def test_real_host_builtin_is_still_rejected():
    """The narrowing must not weaken the check it exists to perform."""
    kernel_mu = (
        "__global__ void k() {}\n"
        "void h() { int n = blockDim.x; }\n"
    )
    reason = validate_musa_bundle_semantics(bundle(kernel_mu))
    assert reason is not None
    assert "kernel.mu:2:" in reason
    assert "blockDim" in reason
    assert "outside any __global__ kernel body" in reason


def test_builtin_inside_global_body_is_accepted():
    kernel_mu = (
        "__global__ void k() {\n"
        "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "}\n"
    )
    assert validate_musa_bundle_semantics(bundle(kernel_mu)) is None


def test_reported_line_number_does_not_drift_past_a_comment():
    """A comment on line 2 must not shift the reported line of a real hit."""
    kernel_mu = (
        "#include <cstdint>\n"          # 1
        "// blockDim. mentioned here\n"  # 2
        "__global__ void k() {\n"        # 3
        "    int i = 0;\n"               # 4
        "}\n"                            # 5
        "void h() {\n"                   # 6
        "    int n = blockDim.x;\n"      # 7
        "}\n"                            # 8
    )
    reason = validate_musa_bundle_semantics(bundle(kernel_mu))
    assert reason is not None
    assert "kernel.mu:7:" in reason


# ---------------------------------------------------------------------------
# The stripper's own invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "// one line comment\nint a;\n",
        "/*\n * multi\n * line\n */\nint a;\n",
        'const char* s = "a\\\nb";\nint a;\n',  # string line continuation
        "/* unclosed block comment\nstill comment\nmore\n",
        'auto s = R"delim(raw\nstring)delim";\nint a;\n',
        "int a; // trailing\nint b;\n",
        "int a;\n\n\nint b;\n",
        "",
    ],
    ids=[
        "line-comment",
        "block-comment",
        "string-continuation",
        "unclosed-block-comment",
        "raw-string",
        "trailing-comment",
        "blank-lines",
        "empty",
    ],
)
def test_stripper_preserves_line_count(source):
    """Line numbers are the only coordinate in error messages, so they must hold."""
    stripped = _strip_cpp_comments_and_strings(source)
    assert len(stripped.splitlines()) == len(source.splitlines())


def test_stripper_blanks_comment_content():
    source = "// Requires n_vec divisible by 2 * blockDim.\nint a;\n"
    stripped = _strip_cpp_comments_and_strings(source)
    assert "blockDim" not in stripped
    assert "Requires" not in stripped


def test_stripper_keeps_real_code_verbatim():
    source = (
        "// a comment\n"
        "int n = blockDim.x;\n"
        'const char* s = "hello";\n'
    )
    stripped = _strip_cpp_comments_and_strings(source)
    assert "int n = blockDim.x;" in stripped
    assert "const char* s =" in stripped
    assert "hello" not in stripped


def test_stripper_does_not_treat_comment_marker_inside_string_as_comment():
    """``"http://x"`` must not open a line comment."""
    source = 'const char* url = "http://example.com";\nint a;\n'
    stripped = _strip_cpp_comments_and_strings(source)
    assert "int a;" in stripped
    assert "example.com" not in stripped
    assert len(stripped.splitlines()) == 2


def test_stripper_does_not_treat_quote_inside_comment_as_string():
    """``// it's a "quote`` must not open a string literal."""
    source = '// it\'s a "quote\nint a;\n'
    stripped = _strip_cpp_comments_and_strings(source)
    assert "int a;" in stripped
    assert "quote" not in stripped
    assert len(stripped.splitlines()) == 2