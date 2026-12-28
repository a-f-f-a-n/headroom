"""Interchangeable scheduling policies for Headroom."""

from headroom.schedulers.adaptive import HeadroomAdaptivePolicy, HeadroomAdaptiveV2Policy
from headroom.schedulers.base import BatchPlan, SchedulerPolicy
from headroom.schedulers.baselines import (
    FCFSPolicy,
    RoundRobinPolicy,
    SJFOraclePolicy,
    SkipJoinMLFQPolicy,
    SRPTOraclePolicy,
)
from headroom.schedulers.experimental import AdaptiveV3
from headroom.schedulers.guarded import (
    GuardedV4,
    HybridGuardedV4,
    OnlineGuardedV4,
    PageGuardedV4,
    SlackGuardedV4,
    TableGuardedV4,
)
from headroom.schedulers.memory_aware import (
    KVCacheAwarePolicy,
    NestedWAITPolicy,
)
from headroom.schedulers.phase_aware import PascalPhaseAwarePolicy
from headroom.schedulers.slo_aware import (
    CascadeBudgetPolicy,
    EDFPolicy,
    LSTFPolicy,
)

POLICY_REGISTRY: dict[str, type[SchedulerPolicy]] = {
    "guarded_v4": GuardedV4,
    "guarded_v4_slack": SlackGuardedV4,
    "adaptive_v3": AdaptiveV3,
    TableGuardedV4.name: TableGuardedV4,
    OnlineGuardedV4.name: OnlineGuardedV4,
    PageGuardedV4.name: PageGuardedV4,
    HybridGuardedV4.name: HybridGuardedV4,
    "fcfs": FCFSPolicy,
    "rr": RoundRobinPolicy,
    "sjf_oracle": SJFOraclePolicy,
    "srpt_oracle": SRPTOraclePolicy,
    "skip_join_mlfq": SkipJoinMLFQPolicy,
    "edf": EDFPolicy,
    "lstf": LSTFPolicy,
    "cascade_budget": CascadeBudgetPolicy,
    "kv_cache_aware": KVCacheAwarePolicy,
    "nested_wait": NestedWAITPolicy,
    "pascal_phase": PascalPhaseAwarePolicy,
    "headroom_adaptive": HeadroomAdaptivePolicy,
    "headroom_adaptive_v2": HeadroomAdaptiveV2Policy,
}


def make_policy(name: str, **kwargs) -> SchedulerPolicy:
    """Instantiate a registered scheduler policy by name."""
    if name not in POLICY_REGISTRY:
        available = ", ".join(sorted(POLICY_REGISTRY))
        raise ValueError(f"Unknown policy {name!r}. Available: {available}")
    return POLICY_REGISTRY[name](**kwargs)


__all__ = [
    "GuardedV4",
    "BatchPlan",
    "SchedulerPolicy",
    "FCFSPolicy",
    "RoundRobinPolicy",
    "SJFOraclePolicy",
    "SRPTOraclePolicy",
    "SkipJoinMLFQPolicy",
    "EDFPolicy",
    "LSTFPolicy",
    "CascadeBudgetPolicy",
    "KVCacheAwarePolicy",
    "NestedWAITPolicy",
    "PascalPhaseAwarePolicy",
    "HeadroomAdaptivePolicy",
    "HeadroomAdaptiveV2Policy",
    "POLICY_REGISTRY",
    "make_policy",
]
