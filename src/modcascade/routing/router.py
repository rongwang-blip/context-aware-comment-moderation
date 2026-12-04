"""The fast tier's routing rule for one comment and one task."""

from __future__ import annotations

from modcascade.common.contract import Route, TaskScore
from modcascade.common.settings import TaskSpec
from modcascade.routing.policies import EscalationPolicy, confidence

# The catch-all reason most sites offer; removing with it needs an explanation, which decisions carry
OTHER_REASON = "other"


def route_task(
    task: TaskSpec, p_violation: float, context_sensitivity: float | None, policy: EscalationPolicy
) -> TaskScore:
    """Escalate if the policy's score reaches the task's threshold; otherwise act on the classifier's label."""
    escalation = float(policy.score(p_violation, context_sensitivity))
    if escalation >= task.escalation_threshold:
        route = Route.ESCALATE
    elif p_violation >= task.decision_threshold:
        route = Route.REMOVE
    else:
        route = Route.ALLOW
    return TaskScore(
        task=task.name,
        p_violation=p_violation,
        confidence=float(confidence(p_violation)),
        context_sensitivity=context_sensitivity,
        escalation_score=escalation,
        route=route,
        decision_threshold=task.decision_threshold,
        escalation_threshold=task.escalation_threshold,
        context_weight=getattr(policy, "weight", None),
    )


def resolve_reason(reason: str, allowed: list[str] | None) -> str:
    """The task's reason if the community offers it, else the catch-all."""
    return reason if allowed is None or reason in allowed else OTHER_REASON
