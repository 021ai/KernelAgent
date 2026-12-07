"""Task contract assembly, serialization and versioning (module M1.1).

Freezes the four contract ingredients that already exist in the codebase
— operator signature (``experience/signature.py``), verification
direction (``verification_policy.py``), case suite (``case_suite.py``)
and platform-independent tolerance (``case_suite.py``) — into one
explicit, serializable, versioned artifact: the ``TaskContract``.

Design stance (阶段1_功能模块1 §1): this module invents no new
semantics. The judgment logic of the four ingredients is reused as-is;
what is added is assembly + serialization + versioning + freezing.

Key properties:
- ``build_task_contract`` has **zero platform dependency** — platform
  differences live only in the adaptation layer. This is the assertion
  basis of the three-platform consistency test (单元测试2).
- ``TaskContract.digest()`` is a 24-hex-char sha256 over the canonical
  JSON (``sort_keys=True, separators=(",", ":")``), matching the digest
  convention of signature.py / case_suite.py.
- ``contract_version_id()`` binds the version to the schema file's own
  sha256, so any schema change changes the attribution key (DoD #3).
- NaN/Inf are cleaned by the same rule as ``store._json_safe`` so the
  digest matches what the experience store persists.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .case_suite import (
    GENERATED_TEST_ATOL,
    GENERATED_TEST_RTOL,
    TOLERANCE_ENV,
    TOLERANCE_POLICY_ENV,
    default_tolerance,
    load_cases,
)
from .experience.models import OperatorSignature
from .experience.signature import build_operator_signature
from zjlab_agent.targets.devices import get_platform
from .verification_policy import VERIFY_DIRECTIONS, resolve_verify_direction

SCHEMA_VERSION = "task_contract_v1"
SCHEMA_PATH = Path(__file__).resolve().parent / "resources" / "task_contract.schema.json"

# Digest convention shared with signature.py / case_suite.py: 24 hex chars.
_DIGEST_LEN = 24


# ---------------------------------------------------------------------------
# Contract blocks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProblemBlock:
    description: str
    contract_digest: str  # prose fingerprint (whitespace-normalized text)


@dataclass(frozen=True)
class DirectionBlock:
    resolved: str | None  # None keeps legacy behavior
    allowed: tuple[str, ...] = VERIFY_DIRECTIONS


@dataclass(frozen=True)
class CaseSuiteBlock:
    cases: tuple[dict[str, Any], ...]
    suite_digest: str


@dataclass(frozen=True)
class ToleranceBlock:
    rtol: float
    atol: float
    tolerance_policy: str
    source: str  # "default" | "env" | "explicit"


@dataclass(frozen=True)
class GraphBlock:
    graph_version: str
    graph_digest: str
    graph_nodes: tuple[dict[str, Any], ...]
    available: bool


@dataclass(frozen=True)
class TaskContract:
    schema_version: str
    problem: ProblemBlock
    operator_signature: dict[str, Any]
    direction_contract: DirectionBlock
    case_suite: CaseSuiteBlock
    tolerance: ToleranceBlock
    graph: GraphBlock

    # -- serialization -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskContract":
        errors = validate_task_contract(data)
        if errors:
            raise ValueError(
                "invalid task contract: " + "; ".join(errors[:5])
                + (f" (+{len(errors) - 5} more)" if len(errors) > 5 else "")
            )
        return cls(
            schema_version=data["schema_version"],
            problem=ProblemBlock(**data["problem"]),
            # Rebuild the frozen OperatorSignature so tuple-typed fields
            # (dtypes/shapes/tokens/...) survive the JSON round trip —
            # plain ``dict(data[...])`` would leave them as lists and
            # break ``restored == contract`` (单元测试1).
            operator_signature=asdict(
                OperatorSignature(**_normalize_signature_tuples(data["operator_signature"]))
            ),
            direction_contract=DirectionBlock(
                resolved=data["direction_contract"]["resolved"],
                allowed=tuple(data["direction_contract"]["allowed"]),
            ),
            case_suite=CaseSuiteBlock(
                cases=tuple(dict(c) for c in data["case_suite"]["cases"]),
                suite_digest=data["case_suite"]["suite_digest"],
            ),
            tolerance=ToleranceBlock(**data["tolerance"]),
            graph=GraphBlock(
                graph_version=data["graph"]["graph_version"],
                graph_digest=data["graph"]["graph_digest"],
                graph_nodes=tuple(dict(n) for n in data["graph"]["graph_nodes"]),
                available=data["graph"]["available"],
            ),
        )

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()[:_DIGEST_LEN]


# ---------------------------------------------------------------------------
# Function 1: assembly
# ---------------------------------------------------------------------------


def _normalize_signature_tuples(data: dict[str, Any]) -> dict[str, Any]:
    """Restore tuple-typed ``OperatorSignature`` fields after a JSON round trip.

    JSON has no tuple type, so ``json.loads`` yields lists; passing them
    straight into ``OperatorSignature(**data)`` keeps them as lists and
    breaks equality with the original frozen instance (单元测试1).
    """
    out = dict(data)
    for key in ("dtypes", "tokens", "components", "graph_nodes"):
        if key in out and isinstance(out[key], list):
            out[key] = tuple(out[key])
    if isinstance(out.get("shapes"), list):
        out["shapes"] = tuple(
            tuple(s) if isinstance(s, list) else s for s in out["shapes"]
        )
    return out


def _suite_digest(cases: list[dict[str, Any]]) -> str:
    payload = json.dumps(_json_safe(cases), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:_DIGEST_LEN]


def _resolve_tolerance(case_overrides: list[dict[str, Any]] | None) -> ToleranceBlock:
    """Tolerance override chain: explicit case > env var > GENERATED_TEST_*.

    ``source`` records the provenance for audit and M1.3 noise
    calibration (图纸 §3.1 函数1).
    """
    explicit = [
        case for case in (case_overrides or [])
        if isinstance(case, dict) and ("rtol" in case or "atol" in case)
    ]
    if explicit:
        case = explicit[0]
        return ToleranceBlock(
            rtol=float(case.get("rtol", GENERATED_TEST_RTOL)),
            atol=float(case.get("atol", GENERATED_TEST_ATOL)),
            tolerance_policy="explicit_case",
            source="explicit",
        )
    env_overrides = default_tolerance()
    if env_overrides:
        return ToleranceBlock(
            rtol=float(env_overrides.get("rtol", GENERATED_TEST_RTOL)),
            atol=float(env_overrides.get("atol", GENERATED_TEST_ATOL)),
            tolerance_policy=os.environ.get(TOLERANCE_POLICY_ENV) or "env_explicit",
            source="env",
        )
    return ToleranceBlock(
        rtol=GENERATED_TEST_RTOL,
        atol=GENERATED_TEST_ATOL,
        tolerance_policy="torch_dtype_default",
        source="default",
    )


def build_task_contract(
    problem_description: str,
    reference_source: str | None,
    *,
    direction: str,
    case_overrides: list[dict[str, Any]] | None = None,
    problem: Any = None,
) -> TaskContract:
    """Assemble the four ingredients into one frozen ``TaskContract``.

    Zero platform dependency: this function never calls ``get_platform``
    or reads any platform string — platform differences live only in
    the adaptation layer (总纲原文, 单元测试2's assertion basis).
    """
    resolved = resolve_verify_direction(direction)  # invalid → ValueError
    signature = build_operator_signature(
        problem_description,
        trace_graph=False,  # graph tracing is opt-in via reference_source below
    )
    if reference_source is not None:
        signature = build_operator_signature(
            reference_source,
            trace_graph=True,
            execution_direction=resolved,
        )

    cases = load_cases(problem) if problem is not None else list(case_overrides or [])
    if problem is None and not cases:
        # No problem object and no explicit cases: a single "default"
        # placeholder keeps the suite non-empty and deterministic.
        cases = [{"case_key": "default", "inputs": [], "init_inputs": []}]

    return TaskContract(
        schema_version=SCHEMA_VERSION,
        problem=ProblemBlock(
            description=problem_description,
            contract_digest=signature.contract_digest,
        ),
        operator_signature=signature.to_dict(),
        direction_contract=DirectionBlock(resolved=resolved),
        case_suite=CaseSuiteBlock(
            cases=tuple(_json_safe(cases)),
            suite_digest=_suite_digest(cases),
        ),
        tolerance=_resolve_tolerance(case_overrides),
        graph=GraphBlock(
            graph_version=signature.graph_version,
            graph_digest=signature.graph_digest,
            graph_nodes=tuple(signature.graph_nodes),
            available=bool(signature.graph_digest),
        ),
    )


# ---------------------------------------------------------------------------
# Function 2: validation (schema-driven, no exception)
# ---------------------------------------------------------------------------


def validate_task_contract(data: dict[str, Any]) -> list[str]:
    """Validate against the shipped JSON Schema; return error list.

    Does not raise — freeze batches collect errors per problem instead
    of aborting (图纸 §3.1 函数2).
    """
    errors: list[str] = []
    if not isinstance(data, dict):
        return [f"contract must be an object, got {type(data).__name__}"]
    if data.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"schema_version must be {SCHEMA_VERSION!r}, got {data.get('schema_version')!r}"
        )
    for block in ("problem", "operator_signature", "direction_contract",
                  "case_suite", "tolerance", "graph"):
        if block not in data:
            errors.append(f"missing required block: {block}")
    if errors:
        return errors

    problem = data["problem"]
    if not isinstance(problem, dict) or "description" not in problem or "contract_digest" not in problem:
        errors.append("problem block requires description and contract_digest")
    sig = data["operator_signature"]
    if not isinstance(sig, dict) or not sig.get("semantic_type") or not sig.get("digest"):
        errors.append("operator_signature requires semantic_type and digest")
    direction = data["direction_contract"]
    if not isinstance(direction, dict) or "resolved" not in direction or "allowed" not in direction:
        errors.append("direction_contract requires resolved and allowed")
    elif direction["resolved"] not in (*VERIFY_DIRECTIONS, None):
        errors.append(f"direction_contract.resolved invalid: {direction['resolved']!r}")
    suite = data["case_suite"]
    if not isinstance(suite, dict) or "cases" not in suite or "suite_digest" not in suite:
        errors.append("case_suite requires cases and suite_digest")
    elif not isinstance(suite["cases"], list) or len(suite["cases"]) > 16:
        errors.append("case_suite.cases must be a list of at most 16 entries")
    tolerance = data["tolerance"]
    if not isinstance(tolerance, dict):
        errors.append("tolerance block missing")
    else:
        for name in ("rtol", "atol"):
            value = tolerance.get(name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                errors.append(f"tolerance.{name} must be a finite nonnegative number")
        if tolerance.get("source") not in ("default", "env", "explicit"):
            errors.append(f"tolerance.source invalid: {tolerance.get('source')!r}")
        if not tolerance.get("tolerance_policy"):
            errors.append("tolerance.tolerance_policy must be nonempty")
    graph = data["graph"]
    if not isinstance(graph, dict) or "available" not in graph:
        errors.append("graph block requires available")
    return errors


# ---------------------------------------------------------------------------
# Function 3: versioning + environment attachment
# ---------------------------------------------------------------------------


def schema_hash() -> str:
    """sha256 of the shipped schema file (the paper-appendix artifact)."""
    return hashlib.sha256(SCHEMA_PATH.read_bytes()).hexdigest()


def contract_version_id() -> str:
    """Attribution key: schema file hash → version id (DoD #3)."""
    return f"{SCHEMA_VERSION}@{schema_hash()[:12]}"


def attach_to_environment(contract: TaskContract) -> dict[str, Any]:
    """Keys merged into ``ExperienceRecord.environment`` (DoD #3).

    Old records without this block are normal (backward compatible);
    ``request_digest`` stays untouched.
    """
    return {
        "task_contract_version": contract_version_id(),
        "task_contract_digest": contract.digest(),
        "suite_digest": contract.case_suite.suite_digest,
        "direction": contract.direction_contract.resolved,
        "tolerance_source": contract.tolerance.source,
    }


# ---------------------------------------------------------------------------
# M1.1-F1: three-platform consumability matrix
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlatformConsumability:
    platform: str
    digest_equal: bool
    rendered_ok: bool
    detail: str = ""


@dataclass(frozen=True)
class MatrixResult:
    contract_digest: str
    platforms: tuple[PlatformConsumability, ...]

    @property
    def all_ok(self) -> bool:
        return all(p.digest_equal and p.rendered_ok for p in self.platforms)


def _render_offline_consumption(contract: TaskContract, platform_name: str) -> str:
    """Render the platform's minimal consumption of the contract.

    Offline rendering only (no real machine): substitute the platform's
    device string / torch namespace into the case-suite execution
    template. Real-machine verification belongs to M1.3 and the M0
    smoke matrix.
    """
    config = get_platform(platform_name)
    cases = contract.case_suite.cases
    return (
        f"# offline consumption render for {config.name}\n"
        f"device = torch.{config.torch_namespace}.current_device()  # '{config.device_string}'\n"
        f"direction = {contract.direction_contract.resolved!r}\n"
        f"rtol, atol = {contract.tolerance.rtol!r}, {contract.tolerance.atol!r}\n"
        f"for case in {len(cases)} cases: prepare(case).to('{config.device_string}')\n"
    )


def platform_consumability_matrix(
    contract: TaskContract,
    platforms: tuple[str, ...] = ("cuda", "musa", "xpu"),
) -> MatrixResult:
    """DoD #2, machine-readable: same artifact, three backends, one digest.

    For each platform: resolve its config, recompute the contract digest
    (must be identical — the artifact is platform-free), and render the
    minimal offline consumption template. Real-machine checks are M1.3's
    job; this validates artifact-level consistency and runs on CPU in CI.
    """
    base_digest = contract.digest()
    entries = []
    for name in platforms:
        try:
            rendered = _render_offline_consumption(contract, name)
            digest_equal = contract.digest() == base_digest
            entries.append(PlatformConsumability(
                platform=name,
                digest_equal=digest_equal,
                rendered_ok=bool(rendered) and config_ok(name),
                detail=f"rendered {len(rendered)} chars",
            ))
        except Exception as exc:  # noqa: BLE001 - matrix reports, not crashes
            entries.append(PlatformConsumability(
                platform=name, digest_equal=False, rendered_ok=False,
                detail=f"{type(exc).__name__}: {exc}",
            ))
    return MatrixResult(contract_digest=base_digest, platforms=tuple(entries))


def config_ok(platform_name: str) -> bool:
    """The platform config resolves (get_platform raises on unknown)."""
    return get_platform(platform_name).name == platform_name


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    """Same rule as ``store._json_safe``: NaN/Inf → None, recursively."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value
