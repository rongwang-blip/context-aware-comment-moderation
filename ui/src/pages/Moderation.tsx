import { ChevronRight, Inbox, MessageSquarePlus, Search, Sparkles, Trash2 } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { api, json } from "@/api";
import { ActionBadge, fmt, Meter, tierColor, tierLabel, TierBadge } from "@/components/common";
import {
  AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription, AlertDialogFooter,
  AlertDialogHeader, AlertDialogTitle, AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Separator } from "@/components/ui/separator";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import type { Status } from "@/App";
import type { Decision, Info, Item, Tier } from "@/types";

type Filter = "all" | "remove" | "review" | "allow" | "escalated";
const filters: { value: Filter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "remove", label: "Removed" },
  { value: "review", label: "Review" },
  { value: "allow", label: "Allowed" },
  { value: "escalated", label: "Escalated" },
];
const escalated = (d: Decision) => d.scores.some((s) => s.route === "escalate");

interface Recent {
  total: number;
  demo_running: boolean;
  items: Item[];
}

export default function ModerationPage({ info, onStatus }: { info: Info | null; onStatus: (s: Status) => void }) {
  const [recent, setRecent] = useState<Recent>({ total: 0, demo_running: false, items: [] });
  const [loaded, setLoaded] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const [filter, setFilter] = useState<Filter>("all");
  const [search, setSearch] = useState("");
  const [live, setLive] = useState(true);
  const demoWasRunning = useRef(false);

  const refresh = useCallback(async () => {
    try {
      setRecent(await api<Recent>("/v1/recent?limit=500"));
      setLoaded(true);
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

  useEffect(() => {
    if (demoWasRunning.current && !recent.demo_running) toast.success("Demo comments loaded");
    demoWasRunning.current = recent.demo_running;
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
      toast.info(`Streaming ${r.queued} validation comments through the cascade…`);
      setRecent((x) => ({ ...x, demo_running: true }));
    } catch (e) {
      toast.error(`Demo: ${(e as Error).message}`);
    }
  }

  async function clearAll() {
    try {
      const r = await api<{ deleted: number }>("/v1/recent", { method: "DELETE" });
      setSelected(null);
      toast.success(`Cleared ${r.deleted} decisions`);
      await refresh();
    } catch (e) {
      toast.error(`Clear: ${(e as Error).message}`);
    }
  }

  return (
    <div className="flex flex-col gap-5">
      <Stats items={recent.items} total={recent.total} />
      <div className="grid gap-5 lg:grid-cols-[minmax(340px,460px)_1fr]">
        <Card className="gap-0 overflow-hidden py-0 lg:h-[calc(100vh-16rem)]">
          <div className="flex flex-col gap-3 border-b p-4">
            <div className="flex items-center gap-2">
              <TryComment onDone={async (id) => { setSelected(id); await refresh(); }} />
              {info?.demo.enabled && (
                <Button variant="outline" size="sm" onClick={loadDemo} disabled={recent.demo_running}>
                  <Sparkles /> {recent.demo_running ? "Loading…" : "Load demo"}
                </Button>
              )}
              <AlertDialog>
                <AlertDialogTrigger asChild>
                  <Button variant="ghost" size="sm" className="ml-auto text-muted-foreground hover:text-destructive" disabled={!recent.total}>
                    <Trash2 /> Clear all
                  </Button>
                </AlertDialogTrigger>
                <AlertDialogContent>
                  <AlertDialogHeader>
                    <AlertDialogTitle>Clear all {recent.total} decisions?</AlertDialogTitle>
                    <AlertDialogDescription>
                      This deletes the stored decisions and their comments from this view. The audit log
                      (decisions.jsonl) is kept.
                    </AlertDialogDescription>
                  </AlertDialogHeader>
                  <AlertDialogFooter>
                    <AlertDialogCancel>Cancel</AlertDialogCancel>
                    <AlertDialogAction variant="destructive" onClick={clearAll}>Clear all</AlertDialogAction>
                  </AlertDialogFooter>
                </AlertDialogContent>
              </AlertDialog>
            </div>
            <div className="relative">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" aria-hidden />
              <Input type="search" placeholder="Search comments" value={search} onChange={(e) => setSearch(e.target.value)} className="pl-8" aria-label="Search comments" />
            </div>
            <div className="flex items-center justify-between gap-2">
              <ToggleGroup type="single" size="sm" variant="outline" value={filter} onValueChange={(v) => v && setFilter(v as Filter)} aria-label="Filter decisions">
                {filters.map((f) => (
                  <ToggleGroupItem key={f.value} value={f.value} className="px-2.5 text-xs data-[state=on]:bg-primary data-[state=on]:text-primary-foreground">{f.label}</ToggleGroupItem>
                ))}
              </ToggleGroup>
              <Tooltip>
                <TooltipTrigger asChild>
                  <Label className="flex items-center gap-1.5 text-xs text-muted-foreground">
                    <Switch checked={live} onCheckedChange={setLive} size="sm" aria-label="Live updates" /> Live
                  </Label>
                </TooltipTrigger>
                <TooltipContent>
                  Refresh every few seconds · {info?.store.persistent ? "saved across restarts" : "in memory: lost on restart"}
                </TooltipContent>
              </Tooltip>
            </div>
          </div>
          <ScrollArea className="min-h-0 flex-1">
            {!loaded ? (
              <p className="p-8 text-center text-sm text-muted-foreground">Loading…</p>
            ) : visible.length === 0 ? (
              <Empty hasAny={recent.items.length > 0} demo={!!info?.demo.enabled} />
            ) : (
              <ul className="divide-y">
                {visible.map(({ request, decision }) => (
                  <ListRow key={decision.decision_id} text={request.text} decision={decision}
                    active={decision.decision_id === selected} onSelect={() => setSelected(decision.decision_id)} />
                ))}
              </ul>
            )}
          </ScrollArea>
        </Card>

        <Card className="py-0">
          {current ? (
            <Detail item={current} info={info} />
          ) : (
            <div className="flex h-full min-h-80 flex-col items-center justify-center gap-2 p-10 text-center text-muted-foreground">
              <ChevronRight className="size-8 opacity-40" aria-hidden />
              <p className="text-sm">Select a comment to see how it moved through the cascade.</p>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}

function Empty({ hasAny, demo }: { hasAny: boolean; demo: boolean }) {
  return (
    <div className="flex flex-col items-center gap-2 p-10 text-center text-muted-foreground">
      <Inbox className="size-8 opacity-40" aria-hidden />
      <p className="text-sm">{hasAny ? "Nothing matches." : `No decisions yet. ${demo ? "Load demo comments or try" : "Try"} one.`}</p>
    </div>
  );
}

function ListRow({ text, decision, active, onSelect }: { text: string; decision: Decision; active: boolean; onSelect: () => void }) {
  const top = decision.scores.length ? Math.max(...decision.scores.map((s) => s.p_violation)) : null;
  return (
    <li>
      <button
        type="button"
        aria-current={active}
        onClick={onSelect}
        className={cn(
          "block w-full px-4 py-3 text-left transition-colors hover:bg-muted/60 focus-visible:bg-muted/60 focus-visible:outline-none",
          active && "bg-muted shadow-[inset_3px_0_0_var(--color-primary)]",
        )}
      >
        <div className="mb-1.5 flex items-center gap-1.5">
          <ActionBadge action={decision.action} />
          <TierBadge tier={decision.decided_by} />
          <span className="ml-auto font-mono text-xs text-muted-foreground tabular-nums">{top == null ? "no text" : `p ${fmt(top)}`}</span>
        </div>
        <p className="line-clamp-2 text-sm">{text || "(no text)"}</p>
      </button>
    </li>
  );
}

function Stats({ items, total }: { items: Item[]; total: number }) {
  const ds = items.map((i) => i.decision);
  const count = (f: (d: Decision) => boolean) => ds.filter(f).length;
  const lat = ds.map((d) => d.latency_ms).sort((a, b) => a - b);
  const tiers: Tier[] = ["fast", "llm", "human", "rule"];
  const stat = (label: string, value: string | number, accent?: string) => (
    <Card className="gap-1 py-4">
      <CardContent className="px-4">
        <p className="text-xs text-muted-foreground">{label}</p>
        <p className={cn("text-2xl font-semibold tabular-nums", accent)}>{value}</p>
      </CardContent>
    </Card>
  );
  return (
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-7">
      {stat(total > ds.length ? `Stored (stats: latest ${ds.length})` : "Stored comments", total)}
      {stat("Allowed", count((d) => d.action === "allow"), "text-allow")}
      {stat("Removed", count((d) => d.action === "remove"), "text-remove")}
      {stat("Sent to review", count((d) => d.action === "review"), "text-review")}
      {stat("Escalated past fast tier", ds.length ? `${Math.round((100 * count(escalated)) / ds.length)}%` : "–")}
      {stat("Median latency", lat.length ? `${Math.round(lat[Math.floor(lat.length / 2)])} ms` : "–")}
      <Card className="col-span-2 gap-1 py-4 sm:col-span-3 lg:col-span-1">
        <CardContent className="px-4">
          <p className="text-xs text-muted-foreground">Decided by</p>
          <div className="mt-2 flex h-2 overflow-hidden rounded-full bg-muted" role="img" aria-label="Share of decisions by tier">
            {tiers.map((tier) => {
              const n = count((d) => d.decided_by === tier);
              return n ? <span key={tier} className={tierColor[tier]} style={{ width: `${(100 * n) / ds.length}%` }} title={`${tierLabel[tier]}: ${n}`} /> : null;
            })}
          </div>
          <div className="mt-2 flex flex-wrap gap-x-2 gap-y-0.5 text-xs text-muted-foreground">
            {tiers.map((t) => [t, count((d) => d.decided_by === t)] as const).filter(([, n]) => n).map(([t, n]) => (
              <span key={t} className="flex items-center gap-1"><span className={cn("size-1.5 rounded-full", tierColor[t])} />{tierLabel[t]} {n}</span>
            ))}
            {!ds.length && "–"}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

function TryComment({ onDone }: { onDone: (decisionId: string) => Promise<void> }) {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const [parent, setParent] = useState("");
  const [busy, setBusy] = useState(false);
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button size="sm"><MessageSquarePlus /> Try a comment</Button>
      </DialogTrigger>
      <DialogContent>
        <form
          className="flex flex-col gap-4"
          onSubmit={async (e) => {
            e.preventDefault();
            setBusy(true);
            try {
              const d = await api<Decision>("/v1/moderate", { method: "POST", ...json({ comment_id: `ui-${Date.now().toString(36)}`, text, parent_text: parent || null }) });
              setOpen(false);
              setText("");
              setParent("");
              toast.success(`Decision: ${d.action}, by ${tierLabel[d.decided_by].toLowerCase()}`);
              await onDone(d.decision_id);
            } catch (err) {
              toast.error((err as Error).message);
            } finally {
              setBusy(false);
            }
          }}
        >
          <DialogHeader>
            <DialogTitle>Try a comment</DialogTitle>
            <DialogDescription>It goes through the cascade like a posted comment and appears in the list.</DialogDescription>
          </DialogHeader>
          <div className="space-y-2">
            <Label htmlFor="try-text">Comment</Label>
            <Textarea id="try-text" required value={text} onChange={(e) => setText(e.target.value)} rows={3} autoFocus />
          </div>
          <div className="space-y-2">
            <Label htmlFor="try-parent">Parent comment <span className="font-normal text-muted-foreground">(optional, for context)</span></Label>
            <Textarea id="try-parent" value={parent} onChange={(e) => setParent(e.target.value)} rows={2} />
          </div>
          <DialogFooter>
            <Button type="submit" disabled={busy || !text.trim()}>{busy ? "Moderating…" : "Moderate"}</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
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
    else if (failed) steps.push({ name: "LLM tier", state: "warn", label: "failed", note: "error or timeout" });
    else if (t === "llm") steps.push({ name: "LLM tier", state: "decided", label: "decided", note: decision.action, tone: "llm" });
    else steps.push({ name: "LLM tier", state: "passed", label: "unsure", note: "uncertainty over threshold" });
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

function Detail({ item: { request, decision }, info }: { item: Item; info: Info | null }) {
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
        </CardTitle>
        <CardDescription className="font-mono text-xs">
          comment {request.comment_id} · {Math.round(decision.latency_ms)} ms
          {decision.model_versions.config && ` · config ${decision.model_versions.config}`}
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
