"""M2.4-T5: client roundtrip + timeout + idempotency."""
from __future__ import annotations

import json
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler

from reward_service.server import RewardRequest, handle_reward_request, PENALTY_SPEEDUP_RATIO
from reward_service.client import RewardServiceClient


class _RewardHandler(BaseHTTPRequestHandler):
    """In-memory HTTP stub that delegates to handle_reward_request."""

    audit_log = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        request = RewardRequest(
            candidate_kernel=body["candidate_kernel"],
            parent_kernel=body["parent_kernel"],
            case_suite=body["case_suite"],
            contract_digest=body["contract_digest"],
            direction=body.get("direction", "maximize"),
        )

        def fake_measure(kernel_dict):
            ms = 10.0 if "parent" in kernel_dict.get("kernel", "") else 5.0
            return {
                "samples_ms": [ms] * 3,  # WINDOWS = 3
                "case_measurements": [
                    {"case_key": "c1", "inputs": "x", "samples_ms": [ms] * 3, "time_ms": ms}
                ],
            }

        def fake_verify(kernel, cases):
            return {"verified": True, "validator_used": "stub"}

        result = handle_reward_request(
            request,
            measure_fn=fake_measure,
            verify_fn=fake_verify,
            audit_log=self.audit_log,
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(result.to_dict()).encode())

    def log_message(self, format, *args):
        pass  # suppress logs


def test_client_roundtrip_and_timeout():
    server = HTTPServer(("127.0.0.1", 0), _RewardHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        client = RewardServiceClient(server_url=f"http://127.0.0.1:{port}")
        request = RewardRequest(
            candidate_kernel="# candidate kernel",
            parent_kernel="# parent kernel",
            case_suite=[{"case_key": "c1", "inputs": "x"}],
            contract_digest="abc123",
        )

        # Roundtrip
        result = client.compute_reward(request)
        assert result.verified is True
        assert result.adopt is True
        assert result.speedup_ratio > 1.0
        assert result.penalty is False

        # Idempotency: same request → same audit_id
        result2 = client.compute_reward(request)
        assert result2.audit_id == result.audit_id

        # Timeout: connect to a dead port
        dead_client = RewardServiceClient(server_url="http://127.0.0.1:1", timeout_s=0.1)
        result3 = dead_client.compute_reward(request)
        assert result3.penalty is True
        assert result3.speedup_ratio == PENALTY_SPEEDUP_RATIO
        assert result3.error != ""
    finally:
        server.shutdown()
