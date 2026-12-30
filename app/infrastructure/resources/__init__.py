"""Instance-owned resource guards used by application integrations.

The package intentionally has no database, HTTP, or feature-module imports.
Hosts create an :class:`ArtifactLeaseManager` and pass its leases down to the
operation that owns the artifact lifetime.
"""

from .artifact_leases import (
    ArtifactLease,
    ArtifactLeaseCancelled,
    ArtifactLeaseConflict,
    ArtifactLeaseError,
    ArtifactLeaseManager,
    ArtifactLeaseMode,
    ArtifactLeaseNestingError,
    ArtifactLeaseOwner,
    ArtifactLeaseScope,
    ArtifactLeaseTimeout,
    ArtifactLeaseUpgradeError,
    LeaseMode,
)

__all__ = [
    "ArtifactLease",
    "ArtifactLeaseCancelled",
    "ArtifactLeaseConflict",
    "ArtifactLeaseError",
    "ArtifactLeaseManager",
    "ArtifactLeaseMode",
    "ArtifactLeaseNestingError",
    "ArtifactLeaseOwner",
    "ArtifactLeaseScope",
    "ArtifactLeaseTimeout",
    "ArtifactLeaseUpgradeError",
    "LeaseMode",
]
