# Reward Microservice Contract v1

## Endpoint

`POST /reward`

## Request Schema

```json
{
  "candidate_kernel": "string (kernel source code)",
  "parent_kernel": "string (parent kernel source code)",
  "case_suite": [{"case_key": "string", "inputs": "..."}],
  "contract_digest": "string (operator signature digest, idempotency key component)",
  "direction": "maximize"
}
```

## Response Schema

```json
{
  "schema_version": "reward_service_v1",
  "speedup_ratio": "float (candidate_time / parent_time; >1 = faster)",
  "verified": "bool (sandbox verification passed)",
  "adopt": "bool (interleaved_pair adopt decision)",
  "timing_method": "string (e.g. interleaved_mad_v1)",
  "validator_used": "string (which static guard fired)",
  "audit_id": "string (deterministic idempotency key)",
  "penalty": "bool (true if this is a penalty/fallback result)",
  "error": "string (error description, empty on success)"
}
```

## Penalty Convention

- Timeout / case failure / verification failure → `speedup_ratio=0.0`, `penalty=true`, structured `error` field.
- The service **never raises** — all failures are structured penalty results.

## Idempotency

- `audit_id` is a deterministic hash of (candidate_kernel[:200], parent_kernel[:200], contract_digest, case_count).
- Duplicate requests with the same `audit_id` return the cached result.

## Deployment

- Independent process holding GPU device lock (one evaluation at a time).
- Reuses `measurement_policy.interleaved_pair` for timing (same MAD envelope + MIN_GAIN_PCT as the main gate).
- Sandbox verification via runner static guards (same strength as main verification).

## Compatibility

- HTTP/JSON, no framework dependencies.
- Consumed by stage-2 30B GRPO training via `RewardServiceClient`.
