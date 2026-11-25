"""M2.5-F1: split_train_holdout — family/digest two-level mutex.

The train set and the MUSA holdout set are mutually exclusive at the operator
family level AND the signature digest level (reusing the two-key semantics of
M2.2 ``check_leakage``).  Overlap is reported as a leak, never silently filled.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SCHEMA_VERSION = "pilot_split_v1"

#: Rejection / leak key kinds (aligned with M2.2 audit.KEY_*).
KEY_SIGNATURE_DIGEST = "signature_digest"
KEY_FAMILY_ONLY = "family_only"


@dataclass(frozen=True)
class PilotSample:
    """One verified sample drawn from the experience DB for the pilot."""

    sample_id: str
    family: str
    signature_digest: str
    verified: bool
    kernel_code: str = ""
    platform: str = ""

    def to_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "family": self.family,
            "signature_digest": self.signature_digest,
            "verified": self.verified,
            "kernel_code": self.kernel_code,
            "platform": self.platform,
        }


@dataclass(frozen=True)
class PilotCorpus:
    """A drawn corpus of pilot samples."""

    samples: tuple[PilotSample, ...]

    def to_dict(self) -> dict:
        return {"samples": [s.to_dict() for s in self.samples]}


@dataclass(frozen=True)
class SplitViolation:
    """A mutex violation: a holdout key leaked into the train set."""

    sample_id: str
    key_kind: str  # KEY_SIGNATURE_DIGEST | KEY_FAMILY_ONLY
    heldout_ref: str

    def to_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "key_kind": self.key_kind,
            "heldout_ref": self.heldout_ref,
        }


@dataclass(frozen=True)
class SplitManifest:
    """The split record: keys, ratio, and the mutex assertion result."""

    train_ids: tuple[str, ...]
    holdout_ids: tuple[str, ...]
    holdout_families: tuple[str, ...]
    holdout_digests: tuple[str, ...]
    mutex_ok: bool
    holdout_ratio: float
    violations: tuple[SplitViolation, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "train_ids": list(self.train_ids),
            "holdout_ids": list(self.holdout_ids),
            "holdout_families": list(self.holdout_families),
            "holdout_digests": list(self.holdout_digests),
            "mutex_ok": self.mutex_ok,
            "holdout_ratio": self.holdout_ratio,
            "violations": [v.to_dict() for v in self.violations],
        }


def split_train_holdout(
    corpus: PilotCorpus,
    *,
    holdout_families: list[str] | None = None,
    holdout_digests: list[str] | None = None,
) -> SplitManifest:
    """Split corpus into train / MUSA-holdout with two-level mutex.

    A sample belongs to the holdout set iff its family is in
    ``holdout_families`` OR its signature digest is in ``holdout_digests``.
    Every remaining (train) sample is then checked for leakage: a train sample
    whose digest matches a holdout digest is a hard digest-level leak; one whose
    family matches a holdout family is flagged ``family_only``.  Any violation
    flips ``mutex_ok`` to False (the split is rejected, not silently repaired).
    """

    holdout_families = tuple(holdout_families or ())
    holdout_digests = tuple(holdout_digests or ())
    family_set = set(holdout_families)
    digest_set = set(holdout_digests)

    train_ids: list[str] = []
    holdout_ids: list[str] = []
    violations: list[SplitViolation] = []

    for sample in corpus.samples:
        in_holdout = (
            sample.family in family_set or sample.signature_digest in digest_set
        )
        if in_holdout:
            holdout_ids.append(sample.sample_id)
        else:
            train_ids.append(sample.sample_id)

    # Mutex assertion: no train sample may carry a holdout key.  (With the
    # predicate above this cannot happen by construction, but the mechanical
    # re-scan is the auditable assertion — it also catches callers that pass a
    # corpus whose holdout membership was decided elsewhere.)
    train_set = [s for s in corpus.samples if s.sample_id in set(train_ids)]
    for sample in train_set:
        if sample.signature_digest in digest_set:
            violations.append(
                SplitViolation(
                    sample_id=sample.sample_id,
                    key_kind=KEY_SIGNATURE_DIGEST,
                    heldout_ref=sample.signature_digest,
                )
            )
        elif sample.family in family_set:
            violations.append(
                SplitViolation(
                    sample_id=sample.sample_id,
                    key_kind=KEY_FAMILY_ONLY,
                    heldout_ref=sample.family,
                )
            )

    total = len(corpus.samples)
    ratio = (len(holdout_ids) / total) if total else 0.0
    return SplitManifest(
        train_ids=tuple(train_ids),
        holdout_ids=tuple(holdout_ids),
        holdout_families=holdout_families,
        holdout_digests=holdout_digests,
        mutex_ok=not violations,
        holdout_ratio=ratio,
        violations=tuple(violations),
    )
