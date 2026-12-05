import { ChevronRight } from "lucide-react";
import { ActionBadge, fmt, Meter, TierBadge } from "@/components/common";
import { Badge } from "@/components/ui/badge";
import { CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import { cn } from "@/lib/utils";
import type { Action, Decision, Info, Item } from "@/types";

export const escalated = (d: Decision) => d.scores.some((s) => s.route === "escalate");

/** The gold label, and whether the decision got it right (review isn't scored: a moderator decides). */
export function GoldBadge({ gold, action }: { gold: number; action: Action }) {
  const verdict = action === "review" ? "to a moderator" : (action === "remove") === (gold === 1) ? "correct" : "wrong";
  return (
    <Badge variant="outline" className={cn(verdict === "correct" && "border-allow/40 text-allow", verdict === "wrong" && "border-remove/40 text-remove")}>
      gold: {gold ? "toxic" : "not toxic"} · {verdict}
    </Badge>
  );
}

type StepState = "decided" | "passed" | "skipped" | "warn";

function Step({ name, state, label, note, tone = "fast" }: { name: string; state: StepState; label: string; note: string; tone?: "fast" | "llm" | "human" }) {
  const ring = { fast: "border-tier-fast bg-tier-fast/8", llm: "border-tier-llm bg-tier-llm/8", human: "border-review bg-review/10" }[tone];
  return (
    <div
      className={cn(
        "flex-1 rounded-lg border px-3 py-2.5",
        state === "passed" && "border-foreground/25",
        state === "decided" && cn("border-2", ring),
        state === "skipped" && "border-dashed opacity-50",
        state === "warn" && "border-review/60",
      )}
    >
      <p className="text-[10px] font-medium tracking-wider text-muted-foreground uppercase">{label}</p>
      <p className="text-sm font-semibold">{name}</p>
      <p className="truncate text-xs text-muted-foreground" title={note}>{note || " "}</p>
    </div>
  );
}

function Pipeline({ decision, info }: { decision: Decision; info: Info | null }) {
  const t = decision.decided_by;
  const steps: { name: string; state: StepState; label: string; note: string; tone?: "fast" | "llm" | "human" }[] = [];
  if (t === "rule") {
    steps.push(
      { name: "Fast tier", state: "skipped", label: "skipped", note: "nothing to classify" },
      { name: "Router", state: "decided", label: "decided", note: "allowed by rule" },
      { name: "LLM tier", state: "skipped", label: "skipped", note: "" },
      { name: "Human review", state: "skipped", label: "skipped", note: "" },
    );
  } else {
    const esc = escalated(decision);
    const top = Math.max(...decision.scores.map((s) => s.p_violation));
    const routed = decision.scores.find((s) => s.route === "escalate");
    const threshold = routed?.escalation_threshold ?? (routed && info?.tasks.find((x) => x.name === routed.task)?.escalation_threshold);
    const verdicts = decision.llm;
    const failed = verdicts.length > 0 && verdicts.every((v) => v.error);
    steps.push({ name: "Fast tier", state: "passed", label: "scored", note: `P(violation) ${fmt(top)}` });
    steps.push(esc
      ? { name: "Router", state: "passed", label: "escalated", note: routed ? `score ${fmt(routed.escalation_score, 3)} ≥ ${fmt(threshold ?? null, 3)}` : "" }
      : { name: "Router", state: "decided", label: "decided", note: `${decision.action} on the classifier's label` });
    if (!esc) steps.push({ name: "LLM tier", state: "skipped", label: "not needed", note: "" });
    else if (!verdicts.length) steps.push({ name: "LLM tier", state: "warn", label: "unavailable", note: info && !info.llm_enabled ? "turned off" : "no answer" });
    else if (failed) steps.push({ name: "LLM tier", state: "warn", label: "failed", note: `error or timeout · ${verdicts[0].model || "?"}` });
    else if (t === "llm") steps.push({ name: "LLM tier", state: "decided", label: "decided", note: `${decision.action} · ${verdicts[0].model}`, tone: "llm" });
    else steps.push({ name: "LLM tier", state: "passed", label: "unsure", note: `uncertain · ${verdicts[0].model}` });
    steps.push(t === "human"
      ? { name: "Human review", state: "decided", label: "queued", note: "a moderator decides", tone: "human" }
      : { name: "Human review", state: "skipped", label: "not needed", note: "" });
  }
  return (
    <div className="flex flex-col gap-2 sm:flex-row sm:items-stretch" aria-label="Path through the cascade">
      {steps.map((s, i) => (
        <div key={s.name} className="flex flex-1 items-center gap-2">
          <Step {...s} />
          {i < steps.length - 1 && <ChevronRight className="hidden size-4 shrink-0 text-muted-foreground sm:block" aria-hidden />}
        </div>
      ))}
    </div>
  );
}

/** One decision and the path its comment took through the cascade. With `gold`, also how it compares to the label. */
export function DecisionDetail({ item: { request, decision }, info, gold }: { item: Item; info: Info | null; gold?: { label: number; flip: boolean } }) {
  // Thresholds as they were when this comment was decided (older decisions fall back to today's)
  const current = Object.fromEntries((info?.tasks ?? []).map((t) => [t.name, t]));
  return (
    <>
      <CardHeader className="border-b py-4">
        <CardTitle className="flex flex-wrap items-center gap-2 text-base">
          <ActionBadge action={decision.action} className="text-sm" />
          <span className="text-muted-foreground">by</span>
          <TierBadge tier={decision.decided_by} />
          {decision.reason && <Badge variant="outline">reason: {decision.reason}</Badge>}
          {gold && <GoldBadge gold={gold.label} action={decision.action} />}
          {gold?.flip && <Badge variant="outline">context flip</Badge>}
        </CardTitle>
        <CardDescription className="font-mono text-xs">
          comment {request.comment_id} · {Math.round(decision.latency_ms)} ms
          {decision.model_versions.config && ` · config ${decision.model_versions.config}`}
          {decision.model_versions.llm && ` · LLM ${decision.model_versions.llm}`}
        </CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-5 py-5">
        <section className="space-y-2">
          {request.thread?.title && <p className="text-xs text-muted-foreground">Thread: {request.thread.title}</p>}
          {request.parent_text && (
            <div className="rounded-lg border-l-2 bg-muted/50 px-3 py-2">
              <p className="mb-1 text-xs text-muted-foreground">In reply to</p>
              <p className="text-sm whitespace-pre-wrap text-muted-foreground">{request.parent_text}</p>
            </div>
          )}
          <p className="rounded-lg border px-3 py-2.5 text-sm break-words whitespace-pre-wrap">
            {request.text || "(no text)"}{request.has_media && <Badge variant="outline" className="ml-2">has media</Badge>}
          </p>
        </section>

        <Pipeline decision={decision} info={info} />

        {decision.scores.map((s) => {
          const decisionThreshold = s.decision_threshold ?? current[s.task]?.decision_threshold;
          const escalationThreshold = s.escalation_threshold ?? current[s.task]?.escalation_threshold;
          const weight = s.context_weight ?? (s.decision_threshold == null ? info?.routing.context_weight : null) ?? 0;
          const contextPolicy = s.context_weight != null || (s.decision_threshold == null && info?.routing.policy === "confidence_plus_context");
          const cs = s.context_sensitivity;
          const formula = contextPolicy
            ? `(1 − ${fmt(s.confidence, 3)}) + ${weight} × ${cs == null ? "0" : fmt(cs, 3)} = ${fmt(s.escalation_score, 3)}`
            : `1 − ${fmt(s.confidence, 3)} = ${fmt(s.escalation_score, 3)}`;
          return (
            <section key={s.task} className="rounded-lg border p-4">
              <h3 className="mb-2 flex items-center gap-2 text-sm font-semibold">
                Fast tier · {s.task}
                <Badge variant="secondary" className="font-mono">{s.route}</Badge>
              </h3>
              <Meter label="P(violation)" value={s.p_violation} max={1} tick={decisionThreshold} text={fmt(s.p_violation, 3)} />
              <Meter label="Context sensitivity" value={cs} max={1} text={cs == null ? "no parent" : fmt(cs, 3)} />
              <Meter label="Escalation score" value={s.escalation_score} max={0.5 + (contextPolicy ? weight : 0)} tick={escalationThreshold} text={fmt(s.escalation_score, 3)} />
              <p className="mt-2 font-mono text-xs text-muted-foreground">score {formula} · escalate at ≥ {fmt(escalationThreshold, 3)}</p>
            </section>
          );
        })}

        {decision.llm.map((v) => (
          <section key={v.task} className="rounded-lg border border-tier-llm/30 p-4">
            <h3 className="mb-2 flex items-center gap-2 text-sm font-semibold">
              LLM tier · {v.task}
              {!v.error && <Badge variant="secondary">{v.violates ? "violates" : "doesn't violate"}</Badge>}
              {!v.error && v.p_violation != null && <span className="font-mono text-xs text-muted-foreground">p {fmt(v.p_violation, 3)}</span>}
              {!v.error && v.agreement != null && <span className="font-mono text-xs text-muted-foreground">agreement {fmt(v.agreement)}</span>}
            </h3>
            {v.error ? (
              <p className="text-sm text-destructive">Failed: {v.error}</p>
            ) : (
              <>
                {v.reasoning && <p className="rounded-md border-l-2 border-tier-llm bg-muted/50 px-3 py-2 text-sm">{v.reasoning}</p>}
                <p className="mt-2 font-mono text-xs text-muted-foreground">{v.model || "model"} · {v.prompt_tokens} + {v.completion_tokens} tokens</p>
              </>
            )}
          </section>
        ))}

        {decision.explanation && (
          <>
            <Separator />
            <p className="text-sm text-muted-foreground">{decision.explanation}</p>
          </>
        )}
        <details className="text-xs text-muted-foreground">
          <summary className="cursor-pointer select-none">Audit details</summary>
          <pre className="mt-2 overflow-x-auto rounded-md bg-muted p-3">{JSON.stringify({ decision_id: decision.decision_id, created_at: decision.created_at, model_versions: decision.model_versions }, null, 2)}</pre>
        </details>
      </CardContent>
    </>
  );
}
