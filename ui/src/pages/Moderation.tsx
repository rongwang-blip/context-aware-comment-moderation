import clsx from "clsx";
import { Plus, Sparkles, Trash2 } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api, json } from "../api";
import { ActionChip, Button, Chip, fmt, inputClass, Meter, Panel, SectionTitle, tierLabel, TierChip } from "../components/ui";
import type { Decision, Info, Item, Tier } from "../types";

type Filter = "all" | "remove" | "review" | "allow" | "escalated";
const escalated = (d: Decision) => d.scores.some((s) => s.route === "escalate");

interface Recent {
  total: number;
  demo_running: boolean;
  items: Item[];
}

export default function ModerationPage({ info, onStatus }: {
  info: Info | null;
  onStatus: (s: { ok: boolean; text: string }) => void;
}) {
  const [recent, setRecent] = useState<Recent>({ total: 0, demo_running: false, items: [] });
  const [selected, setSelected] = useState<string | null>(null);
  const [filter, setFilter] = useState<Filter>("all");
  const [search, setSearch] = useState("");
  const [live, setLive] = useState(true);
  const [tryOpen, setTryOpen] = useState(false);
  const [note, setNote] = useState("");

  const refresh = useCallback(async () => {
    try {
      setRecent(await api<Recent>("/v1/recent?limit=500"));
    } catch (e) {
      onStatus({ ok: false, text: (e as Error).message });
    }
  }, [onStatus]);

  useEffect(() => {
    void refresh();
    if (!live) return;
    // Faster while a demo replay streams in, so the list visibly fills
    const timer = setInterval(() => void refresh(), recent.demo_running ? 800 : 3000);
    return () => clearInterval(timer);
  }, [refresh, live, recent.demo_running, info]);

  // The "Streaming…" note is only true while the demo runs
  useEffect(() => {
    if (!recent.demo_running) setNote((n) => (n.startsWith("Streaming") ? "" : n));
  }, [recent.demo_running]);

  const visible = useMemo(() => {
    const q = search.toLowerCase();
    return recent.items.filter(({ request, decision }) => {
      if (filter === "escalated" ? !escalated(decision) : filter !== "all" && decision.action !== filter) return false;
      return !q || request.text.toLowerCase().includes(q) || (request.parent_text ?? "").toLowerCase().includes(q);
    });
  }, [recent.items, filter, search]);

  const current = recent.items.find((i) => i.decision.decision_id === selected) ?? null;

  async function loadDemo() {
    try {
      const r = await api<{ queued: number }>("/v1/demo/replay", { method: "POST", ...json({ n: 50 }) });
      setNote(`Streaming ${r.queued} comments…`);
      setRecent((x) => ({ ...x, demo_running: true }));
    } catch (e) {
      setNote(`Demo: ${(e as Error).message}`);
    }
  }

  async function clearAll() {
    if (!confirm(`Delete all ${recent.total} stored decisions? The audit log is kept.`)) return;
    try {
      const r = await api<{ deleted: number }>("/v1/recent", { method: "DELETE" });
      setSelected(null);
      setNote(`Cleared ${r.deleted} decisions`);
      await refresh();
    } catch (e) {
      setNote(`Clear: ${(e as Error).message}`);
    }
  }

  return (
    <div className="flex flex-col gap-4">
      <Stats items={recent.items} total={recent.total} />
      <div className="grid gap-4 lg:grid-cols-[minmax(320px,440px)_1fr]">
        <Panel className="flex max-h-[calc(100vh-230px)] flex-col overflow-hidden">
          <div className="flex flex-col gap-2 border-b border-slate-200 p-3 dark:border-slate-800">
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="Filter decisions">
              {(["all", "remove", "review", "allow", "escalated"] as Filter[]).map((f) => (
                <button
                  key={f}
                  type="button"
                  aria-pressed={filter === f}
                  onClick={() => setFilter(f)}
                  className={clsx(
                    "rounded-full border px-2.5 py-0.5 text-xs font-medium",
                    filter === f ? "border-slate-900 bg-slate-900 text-white dark:border-slate-100 dark:bg-slate-100 dark:text-slate-900" : "border-slate-200 hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800",
                  )}
                >
                  {{ all: "All", remove: "Removed", review: "Review", allow: "Allowed", escalated: "Escalated" }[f]}
                </button>
              ))}
              <label className="ml-auto flex items-center gap-1.5 text-xs text-slate-500">
                <input type="checkbox" checked={live} onChange={(e) => setLive(e.target.checked)} /> Live
              </label>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <Button small onClick={() => setTryOpen((o) => !o)} aria-expanded={tryOpen}><Plus size={13} aria-hidden /> Try a comment</Button>
              {info?.demo.enabled && (
                <Button small onClick={loadDemo} disabled={recent.demo_running} title="Stream 50 validation comments through the cascade">
                  <Sparkles size={13} aria-hidden /> {recent.demo_running ? "Loading demo…" : "Load demo comments"}
                </Button>
              )}
              <Button small variant="danger" onClick={clearAll} disabled={!recent.total}><Trash2 size={13} aria-hidden /> Clear all</Button>
              <span className="ml-auto text-xs text-slate-500" role="status">
                {note || (info?.store.persistent ? "saved across restarts" : "in memory: lost on restart")}
              </span>
            </div>
            {tryOpen && <TryForm onDone={async (id) => { setSelected(id); await refresh(); }} />}
            <input type="search" placeholder="Search comment text" value={search} onChange={(e) => setSearch(e.target.value)} className={inputClass} aria-label="Search comment text" />
          </div>
          <ul className="overflow-y-auto">
            {visible.length === 0 && (
              <li className="p-8 text-center text-sm text-slate-500">
                {recent.items.length ? "Nothing matches." : "No decisions yet. Load demo comments or try one."}
              </li>
            )}
            {visible.map(({ request, decision }) => {
              const top = decision.scores.length ? Math.max(...decision.scores.map((s) => s.p_violation)) : null;
              const active = decision.decision_id === selected;
              return (
                <li key={decision.decision_id}>
                  <button
                    type="button"
                    aria-current={active}
                    onClick={() => setSelected(decision.decision_id)}
                    className={clsx(
                      "block w-full border-b border-slate-100 px-3 py-2.5 text-left hover:bg-slate-50 dark:border-slate-800 dark:hover:bg-slate-800/60",
                      active && "bg-slate-50 shadow-[inset_3px_0_0] shadow-blue-600 dark:bg-slate-800/60 dark:shadow-blue-400",
                    )}
                  >
                    <div className="mb-1 flex items-center gap-1.5">
                      <ActionChip action={decision.action} />
                      <TierChip tier={decision.decided_by} />
                      <span className="ml-auto text-xs text-slate-500 tabular-nums">{top == null ? "no text" : `p ${fmt(top)}`}</span>
                    </div>
                    <p className="line-clamp-2 text-sm">{request.text || "(no text)"}</p>
                  </button>
                </li>
              );
            })}
          </ul>
        </Panel>
        <Panel className="p-5">
          {current ? <Detail item={current} info={info} /> : <p className="py-16 text-center text-sm text-slate-500">Select a comment to see how it moved through the cascade.</p>}
        </Panel>
      </div>
    </div>
  );
}

function Stats({ items, total }: { items: Item[]; total: number }) {
  const ds = items.map((i) => i.decision);
  const count = (f: (d: Decision) => boolean) => ds.filter(f).length;
  const lat = ds.map((d) => d.latency_ms).sort((a, b) => a - b);
  const tiers: [Tier, string][] = [["fast", "bg-blue-600 dark:bg-blue-400"], ["llm", "bg-violet-600 dark:bg-violet-400"], ["human", "bg-amber-500"], ["rule", "bg-slate-400"]];
  const stat = (value: string | number, label: string) => (
    <Panel className="min-w-28 px-3 py-2">
      <div className="text-xl font-semibold tabular-nums">{value}</div>
      <div className="text-xs text-slate-500 dark:text-slate-400">{label}</div>
    </Panel>
  );
  return (
    <div className="flex flex-wrap gap-2.5">
      {stat(total, total > ds.length ? `Stored (stats: latest ${ds.length})` : "Stored comments")}
      {stat(count((d) => d.action === "allow"), "Allowed")}
      {stat(count((d) => d.action === "remove"), "Removed")}
      {stat(count((d) => d.action === "review"), "Sent to review")}
      {stat(ds.length ? `${Math.round((100 * count(escalated)) / ds.length)}%` : "–", "Escalated past the fast tier")}
      {stat(lat.length ? `${Math.round(lat[Math.floor(lat.length / 2)])} ms` : "–", "Median latency")}
      <Panel className="px-3 py-2">
        <div className="text-xs text-slate-500 dark:text-slate-400">Decided by</div>
        <div className="mt-1.5 flex h-2 w-48 overflow-hidden rounded bg-slate-200 dark:bg-slate-700" role="img" aria-label="Share of decisions by tier">
          {tiers.map(([tier, color]) => {
            const n = count((d) => d.decided_by === tier);
            return n ? <span key={tier} className={color} style={{ width: `${(100 * n) / ds.length}%` }} title={`${tierLabel[tier]}: ${n}`} /> : null;
          })}
        </div>
        <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">
          {tiers.map(([tier]) => [tier, count((d) => d.decided_by === tier)] as const).filter(([, n]) => n).map(([t, n]) => `${tierLabel[t]} ${n}`).join(" · ") || "–"}
        </div>
      </Panel>
    </div>
  );
}

function TryForm({ onDone }: { onDone: (decisionId: string) => Promise<void> }) {
  const [text, setText] = useState("");
  const [parent, setParent] = useState("");
  const [error, setError] = useState("");
  return (
    <form
      className="flex flex-col gap-1.5"
      onSubmit={async (e) => {
        e.preventDefault();
        setError("");
        try {
          const d = await api<Decision>("/v1/moderate", { method: "POST", ...json({ comment_id: `ui-${Date.now().toString(36)}`, text, parent_text: parent || null }) });
          setText("");
          setParent("");
          await onDone(d.decision_id);
        } catch (err) {
          setError((err as Error).message);
        }
      }}
    >
      <textarea required value={text} onChange={(e) => setText(e.target.value)} placeholder="Comment" aria-label="Comment" className={clsx(inputClass, "min-h-14")} />
      <textarea value={parent} onChange={(e) => setParent(e.target.value)} placeholder="Parent comment (optional: used for context)" aria-label="Parent comment" className={clsx(inputClass, "min-h-12")} />
      <div className="flex items-center gap-2">
        <Button type="submit" variant="primary" small>Moderate</Button>
        {error && <span className="text-xs text-red-700 dark:text-red-300">{error}</span>}
      </div>
    </form>
  );
}

type StepState = "decided" | "passed" | "skipped" | "warn";

function Step({ name, state, label, note, tone }: { name: string; state: StepState; label: string; note: string; tone?: "llm" | "human" }) {
  return (
    <div
      className={clsx(
        "rounded-lg border px-3 py-2",
        state === "passed" && "border-blue-600 dark:border-blue-400",
        state === "decided" && !tone && "border-2 border-blue-600 bg-blue-50 dark:border-blue-400 dark:bg-blue-950",
        state === "decided" && tone === "llm" && "border-2 border-violet-600 bg-violet-50 dark:border-violet-400 dark:bg-violet-950",
        state === "decided" && tone === "human" && "border-2 border-amber-600 bg-amber-50 dark:border-amber-400 dark:bg-amber-950",
        state === "skipped" && "border-dashed border-slate-300 opacity-60 dark:border-slate-700",
        state === "warn" && "border-amber-500",
      )}
    >
      <div className="text-[11px] tracking-wide text-slate-500 uppercase dark:text-slate-400">{label}</div>
      <div className="text-sm font-semibold">{name}</div>
      <div className="text-xs text-slate-500 dark:text-slate-400">{note}</div>
    </div>
  );
}

function Steps({ decision, info }: { decision: Decision; info: Info | null }) {
  const t = decision.decided_by;
  if (t === "rule") {
    return (
      <>
        <Step name="Fast tier" state="skipped" label="skipped" note="nothing to classify" />
        <Step name="Router" state="decided" label="decided" note="allowed by rule" />
        <Step name="LLM tier" state="skipped" label="skipped" note="" />
        <Step name="Human review" state="skipped" label="skipped" note="" />
      </>
    );
  }
  const esc = escalated(decision);
  const top = Math.max(...decision.scores.map((s) => s.p_violation));
  const routed = decision.scores.find((s) => s.route === "escalate");
  const threshold = routed?.escalation_threshold ?? (routed && info?.tasks.find((x) => x.name === routed.task)?.escalation_threshold);
  const verdicts = decision.llm;
  const failed = verdicts.length > 0 && verdicts.every((v) => v.error);
  return (
    <>
      <Step name="Fast tier" state="passed" label="scored" note={`P(violation) ${fmt(top)}`} />
      {esc ? (
        <Step name="Router" state="passed" label="escalated" note={routed ? `score ${fmt(routed.escalation_score, 3)} ≥ ${fmt(threshold ?? null, 3)}` : ""} />
      ) : (
        <Step name="Router" state="decided" label="decided" note={`${decision.action} on the classifier's label`} />
      )}
      {!esc ? (
        <Step name="LLM tier" state="skipped" label="not needed" note="" />
      ) : !verdicts.length ? (
        <Step name="LLM tier" state="warn" label="unavailable" note={info && !info.llm_enabled ? "turned off" : "no answer"} />
      ) : failed ? (
        <Step name="LLM tier" state="warn" label="failed" note="error or timeout" />
      ) : t === "llm" ? (
        <Step name="LLM tier" state="decided" tone="llm" label="decided" note={decision.action} />
      ) : (
        <Step name="LLM tier" state="passed" label="unsure" note="uncertainty over threshold" />
      )}
      {t === "human" ? (
        <Step name="Human review" state="decided" tone="human" label="queued" note="a moderator decides" />
      ) : (
        <Step name="Human review" state="skipped" label="not needed" note="" />
      )}
    </>
  );
}

function Detail({ item: { request, decision }, info }: { item: Item; info: Info | null }) {
  // Thresholds as they were when this comment was decided (older decisions fall back to today's)
  const current = Object.fromEntries((info?.tasks ?? []).map((t) => [t.name, t]));
  return (
    <div className="flex flex-col gap-3">
      {request.thread?.title && <p className="text-xs text-slate-500">Thread: {request.thread.title}</p>}
      {request.parent_text && (
        <div>
          <p className="mb-1 text-xs text-slate-500">In reply to</p>
          <p className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm whitespace-pre-wrap text-slate-600 dark:border-slate-700 dark:bg-slate-800/60 dark:text-slate-300">{request.parent_text}</p>
        </div>
      )}
      <div>
        <p className="mb-1 text-xs text-slate-500">Comment {request.comment_id}{request.has_media ? " (has media)" : ""}</p>
        <p className="rounded-lg border border-slate-200 px-3 py-2 text-sm break-words whitespace-pre-wrap dark:border-slate-700">{request.text || "(no text)"}</p>
      </div>

      <div className="grid grid-cols-2 gap-2 md:grid-cols-4" aria-label="Path through the cascade">
        <Steps decision={decision} info={info} />
      </div>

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
          <div key={s.task} className="rounded-lg border border-slate-200 p-3 dark:border-slate-700">
            <SectionTitle>Fast tier · {s.task} → {s.route}</SectionTitle>
            <Meter label="P(violation)" value={s.p_violation} max={1} tick={decisionThreshold} text={fmt(s.p_violation, 3)} />
            <Meter label="Context sensitivity" value={cs} max={1} text={cs == null ? "no parent" : fmt(cs, 3)} />
            <Meter label="Escalation score" value={s.escalation_score} max={0.5 + (contextPolicy ? weight : 0)} tick={escalationThreshold} text={fmt(s.escalation_score, 3)} />
            <p className="font-mono text-xs text-slate-500">escalation score {formula}; escalate at ≥ {fmt(escalationThreshold, 3)}</p>
          </div>
        );
      })}

      {decision.llm.map((v) => (
        <div key={v.task} className="rounded-lg border border-slate-200 p-3 dark:border-slate-700">
          <SectionTitle>LLM tier · {v.task}</SectionTitle>
          {v.error ? (
            <p className="text-sm text-red-700 dark:text-red-300">Failed: {v.error}</p>
          ) : (
            <>
              <p className="text-sm">
                {v.violates ? "Violates" : "Doesn't violate"} the policy
                {v.p_violation != null && ` · p ${fmt(v.p_violation, 3)}`}
                {v.agreement != null && ` · agreement ${fmt(v.agreement)}`}
              </p>
              {v.reasoning && <p className="mt-2 rounded-r border-l-2 border-violet-500 bg-slate-50 px-3 py-2 text-sm dark:bg-slate-800/60">{v.reasoning}</p>}
              <p className="mt-1 font-mono text-xs text-slate-500">{v.model || "model"} · {v.prompt_tokens} + {v.completion_tokens} tokens</p>
            </>
          )}
        </div>
      ))}

      <div className="flex flex-wrap items-center gap-2 border-t border-slate-200 pt-3 dark:border-slate-700">
        <strong className="text-sm">Decision</strong>
        <ActionChip action={decision.action} />
        <TierChip tier={decision.decided_by} />
        {decision.reason && <Chip>reason: {decision.reason}</Chip>}
        {decision.model_versions.config && <Chip>config {decision.model_versions.config}</Chip>}
        <span className="ml-auto text-xs text-slate-500 tabular-nums">{Math.round(decision.latency_ms)} ms</span>
      </div>
      {decision.explanation && <p className="text-xs text-slate-500">{decision.explanation}</p>}
      <details className="text-xs text-slate-500">
        <summary className="cursor-pointer">Audit details</summary>
        <pre className="mt-1 break-all whitespace-pre-wrap">{JSON.stringify({ decision_id: decision.decision_id, created_at: decision.created_at, model_versions: decision.model_versions }, null, 2)}</pre>
      </details>
    </div>
  );
}
