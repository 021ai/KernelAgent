"""A2: ``contract()`` must publish a stable ``operator_signature`` digest.

Gate-2 certification, the birth cell and the leakage check all read
``contract_json.operator_signature.digest``.  Before this change the key did not
exist, so every consumer silently degraded to an empty digest and every operator
looked identical.
"""
import json

import torch

from triton_kernel_agent.case_suite import contract, same_contract
from triton_kernel_agent.experience import (
    ExperienceRecord, SQLiteExperienceStore, build_operator_signature,
)
from triton_kernel_agent.experience.experiment_db import _workload_id


class _Model(torch.nn.Module):
    def forward(self, x):
        return x * x + 0.1 * x


def _contract(**overrides):
    model = _Model()
    inputs = [torch.randn(2, 4)]
    with torch.no_grad():
        output = model(*inputs)
    return contract(model, inputs, output, direction="forward", **overrides)


def test_contract_publishes_a_24_char_operator_signature_digest():
    payload = _contract()
    signature = payload["operator_signature"]
    assert signature["version"] == "operator_signature_v1"
    assert signature["source"] == "case_suite_contract"
    assert len(signature["digest"]) == 24
    assert all(char in "0123456789abcdef" for char in signature["digest"])


def test_operator_signature_digest_is_deterministic_for_the_same_contract():
    first = _contract()
    second = _contract()
    assert (first["operator_signature"]["digest"]
            == second["operator_signature"]["digest"])


def test_operator_signature_digest_does_not_self_reference():
    """The digest must be computed before the key is inserted."""
    payload = _contract()
    without = {key: value for key, value in payload.items()
               if key != "operator_signature"}
    import hashlib
    expected = hashlib.sha256(
        json.dumps(without, sort_keys=True).encode()
    ).hexdigest()[:24]
    assert payload["operator_signature"]["digest"] == expected


def test_same_contract_ignores_operator_signature():
    """Historical workloads have no ``operator_signature``; they must still match."""
    measured = _contract()
    checked = {key: value for key, value in measured.items()
               if key != "operator_signature"}
    assert same_contract(checked, measured) is True
    assert same_contract(measured, checked) is True


def test_same_contract_still_detects_a_real_difference():
    measured = _contract()
    checked = json.loads(json.dumps(measured))
    checked["direction"] = "backward"
    assert same_contract(checked, measured) is False


def test_store_persists_the_operator_signature_digest(tmp_path):
    store = SQLiteExperienceStore(tmp_path / "experiences.sqlite3")
    signature = build_operator_signature(
        "def forward(x): return torch.sigmoid(x)"
    )
    store.add_online(
        ExperienceRecord(
            signature=signature, platform="musa", kernel_backend="musa",
            outcome="generated", kernel_code="source", verified=True,
        ),
        session_id="sess-a2",
    )
    with store._connect() as connection:
        row = connection.execute(
            "SELECT contract_json FROM experiment_workloads"
        ).fetchone()
    stored = json.loads(row[0])["operator_signature"]
    assert stored["digest"] == signature.digest
    assert stored["source"] == "experience_signature"


def test_operator_signature_does_not_change_workload_identity():
    """Adding the derived digest must not re-key existing workloads."""
    signature = build_operator_signature(
        "def forward(x): return torch.sigmoid(x)"
    )
    base = {
        "semantic_type": signature.semantic_type,
        "components": signature.components,
        "dtypes": signature.dtypes,
        "shapes": signature.shapes,
        "direction": "forward",
        "graph_version": signature.graph_version,
        "graph_digest": signature.graph_digest,
        "interface": signature.interface,
    }
    with_signature = dict(base, operator_signature={
        "version": "operator_signature_v1",
        "digest": signature.digest,
        "source": "experience_signature",
    })
    workload = {"semantic_type": signature.semantic_type, "platform": "musa",
                "kernel_backend": "musa"}
    assert (_workload_id(dict(workload, contract=base))
            == _workload_id(dict(workload, contract=with_signature)))