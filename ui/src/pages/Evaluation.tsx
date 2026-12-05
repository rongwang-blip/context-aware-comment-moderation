import { FlaskConical, Play, Trash2 } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { api, json } from "@/api";
import { ActionBadge, fmt, tierColor, tierLabel } from "@/components/common";
import { DecisionDetail, GoldBadge } from "@/components/decision";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import type { Action, EvalItem, EvalMetrics, EvalRun, Info, Tier } from "@/types";

const pct = (x: number | null | undefined, digits = 1) => (x == null ? "–" : `${(100 * x).toFixed(digits)}%`);

/** "0.612–0.801" or "61.2–80.1%" for a confidence interval; "" when the run has none. */
function range(bounds: [number, number] | null | undefined, asPct = false) {
  if (!bounds) return "";
  return asPct ? `${(100 * bounds[0]).toFixed(1)}–${pct(bounds[1])}` : `${fmt(bounds[0], 3)}–${fmt(bounds[1], 3)}`;
}

const kinds = [
  { value: "errors", label: "Errors" },
  { value: "false_remove", label: "False removals" },
  { value: "missed", label: "Missed" },
  { value: "review", label: "To review" },
  { value: "escalated", label: "Escalated" },
  { value: "flips", label: "Context flips" },
  { value: "all", label: "All" },
] as const;
type Kind = (typeof kinds)[number]["value"];

function configSummary(run: EvalRun) {
  const c = run.config;
  if (!c) return "";
  const task = c.tasks ? Object.values(c.tasks)[0] : undefined;
  const policy = c.routing_policy === "confidence_plus_context" ? `context (w = ${c.context_weight})` : "confidence only";
  return `${policy}${task ? ` · escalate ≥ ${fmt(task.escalation_threshold, 3)} · remove ≥ ${fmt(task.decision_threshold)}` : ""}`;
}

export default function EvaluationPage({ info }: { info: Info | null }) {
  const [runs, setRuns] = useState<EvalRun[]>([]);
  const [running, setRunning] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [split, setSplit] = useState<"validation" | "test" | "train">("validation");

  const refresh = useCallback(async () => {
    try {
      const r = await api<{ items: EvalRun[]; running: string | null }>("/v1/eval/runs");
      setRuns(r.items);
      setRunning(r.running);
      setSelected((s) => s ?? r.items.find((x) => x.status === "done")?.id ?? null);
    } catch (e) {
      toast.error((e as Error).message);
    }
  }, []);

  useEffect(() => {
    if (!info?.evaluation.enabled) return;
    void refresh();
    const timer = setInterval(() => void refresh(), running ? 700 : 5000);
    return () => clearInterval(timer);
  }, [refresh, running, info?.evaluation.enabled]);

  // When a run finishes, show it
  const previous = useRef<string | null>(null);
  useEffect(() => {
    if (previous.current && !running) {
      setSelected(previous.current);
      toast.success("Evaluation finished");
    }
    previous.current = running;
  }, [running]);

  async function start() {
    try {
      const r = await api<{ id: string; n: number }>("/v1/eval/runs", { method: "POST", ...json({ split }) });
      setRunning(r.id);
      toast.info(`Running ${r.n} ${split} comments through the cascade…`);
      void refresh();
    } catch (e) {
      toast.error((e as Error).message);
    }
  }

  async function remove(id: string) {
    try {
      await api(`/v1/eval/runs/${id}`, { method: "DELETE" });
      if (selected === id) setSelected(null);
      void refresh();
    } catch (e) {
      toast.error((e as Error).message);
    }
  }

  if (info && !info.evaluation.enabled) {
    return (
      <Card className="mx-auto max-w-2xl">
        <CardHeader>
          <CardTitle>Evaluation is off</CardTitle>
          <CardDescription>
            Set <code>evaluation = true</code> under <code>[service]</code> in config/moderation.toml and restart. It's for
            research; leave it off in production.
          </CardDescription>
        </CardHeader>
      </Card>
    );
  }

  const live = runs.find((r) => r.id === running);
  const current = runs.find((r) => r.id === selected && r.metrics);

  return (
    <div className="mx-auto flex max-w-7xl flex-col gap-5">
      <Card>
        <CardContent className="flex flex-wrap items-center gap-4">
          <div className="grid size-10 place-items-center rounded-lg bg-muted"><FlaskConical className="size-5" aria-hidden /></div>
          <div className="min-w-0 flex-1">
            <h1 className="font-semibold">Evaluate the cascade against the gold labels</h1>
            <p className="text-sm text-muted-foreground">
              Every comment of a split goes through the current configuration as a live site would send it. The labels only
              score the decisions afterwards. Tune on validation; run test once, for the report.
            </p>
          </div>
          <Select value={split} onValueChange={(v) => setSplit(v as typeof split)}>
            <SelectTrigger className="w-36" aria-label="Split"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="validation">Validation</SelectItem>
              <SelectItem value="test">Test</SelectItem>
              <SelectItem value="train">Train</SelectItem>
            </SelectContent>
          </Select>
          <Button onClick={start} disabled={!!running}><Play /> Run evaluation</Button>
          {live && (
            <div className="w-full">
              <div className="mb-1 flex justify-between text-xs text-muted-foreground">
                <span>Running {live.split}…</span>
                <span className="tabular-nums">{live.n_done} / {live.n_total}</span>
              </div>
              <div className="h-1.5 overflow-hidden rounded-full bg-muted">
                <div className="h-full rounded-full bg-primary transition-all" style={{ width: `${(100 * live.n_done) / Math.max(1, live.n_total)}%` }} />
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Runs</CardTitle>
          <CardDescription>Each run records the configuration it ran under: change a threshold, run again, compare.</CardDescription>
        </CardHeader>
        <CardContent>
          {runs.length === 0 ? (
            <p className="text-sm text-muted-foreground">No runs yet. Pick a split and run an evaluation.</p>
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>When</TableHead>
                  <TableHead>Split</TableHead>
                  <TableHead>Configuration</TableHead>
                  <TableHead className="text-right">To LLM</TableHead>
                  <TableHead className="text-right">To review</TableHead>
                  <TableHead className="text-right">Auto accuracy</TableHead>
                  <TableHead className="text-right">Macro-F1 fast alone</TableHead>
                  <TableHead className="text-right">Macro-F1 cascade</TableHead>
                  <TableHead />
                </TableRow>
              </TableHeader>
              <TableBody>
                {runs.map((r) => {
                  const m = r.metrics;
                  return (
                    <TableRow key={r.id} onClick={() => m && setSelected(r.id)} data-state={r.id === selected ? "selected" : undefined}
                      className={cn(m && "cursor-pointer")}>
                      <TableCell className="text-xs text-muted-foreground tabular-nums">{new Date(r.created_at).toLocaleString()}</TableCell>
                      <TableCell>
                        <Badge variant={r.split === "test" ? "default" : "secondary"}>{r.split}</Badge>
                        {r.status !== "done" && <Badge variant="outline" className="ml-1">{r.status === "running" ? `${r.n_done}/${r.n_total}` : r.status}</Badge>}
                      </TableCell>
                      <TableCell className="text-xs">
                        <span className="font-mono">{r.revision}</span> <span className="text-muted-foreground">{configSummary(r)}</span>
                      </TableCell>
                      <TableCell className="text-right tabular-nums">{m ? pct(m.escalation_rate) : "–"}</TableCell>
                      <TableCell className="text-right tabular-nums">{m ? pct(m.review_rate) : "–"}</TableCell>
                      <TableCell className="text-right tabular-nums">{m ? pct(m.auto.accuracy) : "–"}</TableCell>
                      <TableCell className="text-right font-mono tabular-nums">
                        {m ? fmt(m.macro_f1_fast_only, 3) : "–"}
                        {m?.ci?.macro_f1_fast_only && <span className="block text-[11px] text-muted-foreground">{range(m.ci.macro_f1_fast_only)}</span>}
                      </TableCell>
                      <TableCell className="text-right font-mono tabular-nums">
                        <span className="font-semibold">{m ? fmt(m.macro_f1_oracle, 3) : "–"}</span>
                        {m?.ci?.macro_f1_oracle && <span className="block text-[11px] text-muted-foreground">{range(m.ci.macro_f1_oracle)}</span>}
                      </TableCell>
                      <TableCell className="w-10">
                        <Button variant="ghost" size="icon-xs" aria-label="Delete run" onClick={(e) => { e.stopPropagation(); void remove(r.id); }}>
                          <Trash2 />
                        </Button>
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>

      {current?.metrics && <RunResults run={current} metrics={current.metrics} info={info} />}
    </div>
  );
}

function Kpi({ label, value, sub, ci, hint, children }: { label: string; value: string; sub?: string; ci?: string; hint: string; children?: React.ReactNode }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Card className="gap-1 py-4" tabIndex={0}>
          <CardContent className="px-4">
            <p className="text-xs text-muted-foreground">{label}</p>
            <p className="text-2xl font-semibold tabular-nums">{value}</p>
            {ci && <p className="font-mono text-[11px] text-muted-foreground tabular-nums">95% CI {ci}</p>}
            {sub && <p className="text-xs text-muted-foreground">{sub}</p>}
            {children}
          </CardContent>
        </Card>
      </TooltipTrigger>
      <TooltipContent className="max-w-72">{hint}</TooltipContent>
    </Tooltip>
  );
}

function RunResults({ run, metrics: m, info }: { run: EvalRun; metrics: EvalMetrics; info: Info | null }) {
  const tiers: Tier[] = ["fast", "llm", "human", "rule"];
  const delta = m.macro_f1_oracle - m.macro_f1_fast_only;
  const ci = m.ci ?? {};
  const gain = ci.macro_f1_gain;
  return (
    <>
      <div className="flex items-baseline gap-2">
        <h2 className="text-lg font-semibold">Results: {run.split}</h2>
        <span className="text-sm text-muted-foreground">
          {m.n} comments, {m.toxic} toxic · configuration <span className="font-mono">{run.revision}</span>
          {m.ci ? ` · intervals: ${Math.round(100 * (m.ci_level ?? 0.95))}% bootstrap over ${m.bootstrap_resamples} resamples` : " · rerun for confidence intervals"}
        </span>
      </div>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <Kpi label="Sent to the LLM" value={pct(m.escalation_rate)} ci={range(ci.escalation_rate, true)} sub={`${m.escalated} comments · ${m.llm_calls} LLM calls`}
          hint="Comments the router escalated past the fast tier. With the LLM tier off they go to review." />
        <Kpi label="Sent to human review" value={pct(m.review_rate)} sub={`${m.review} comments · ${m.toxic} toxic in the split`}
          hint="Escalated comments the LLM was unsure of, or couldn't answer." />
        <Kpi label="Auto-decided accuracy" value={pct(m.auto.accuracy)} ci={range(ci.auto_accuracy, true)} sub={`coverage ${pct(m.auto.coverage)} · macro-F1 ${fmt(m.auto.macro_f1, 3)}`}
          hint="Accuracy on the comments the system decided itself (allowed or removed)." />
        <Kpi label="Macro-F1" value={fmt(m.macro_f1_oracle, 3)} ci={range(ci.macro_f1_oracle)} sub={`fast tier alone ${fmt(m.macro_f1_fast_only, 3)} · gain ${delta >= 0 ? "+" : ""}${fmt(delta, 3)}`}
          hint="The cascade, with review decisions given the gold label (idealized moderators: an upper bound), vs. the fast tier deciding everything. The gain's interval is paired: both scored on the same resamples.">
          {gain && (
            <Badge variant="outline" className={cn("mt-1.5", gain[0] > 0 ? "border-allow/40 text-allow" : "border-review/40 text-review")}>
              {gain[0] > 0 ? "real gain" : "within noise"} · {range(gain)}
            </Badge>
          )}
        </Kpi>
        <Kpi label="Fast-tier errors escalated" value={pct(m.fast_errors_escalated)} ci={range(ci.fast_errors_escalated, true)} sub={`${m.fast_errors} errors · context flips ${pct(m.context_errors_escalated)} (${range(ci.context_errors_escalated, true) || "–"})`}
          hint="Of the comments the fast tier alone would get wrong, the share the router sent on. The context-flip share is RQ2's measure." />
      </div>

      <div className="grid gap-5 lg:grid-cols-[1fr_1.35fr_1fr]">
        <Card>
          <CardHeader>
            <CardTitle>Decisions vs. gold</CardTitle>
            <CardDescription>Rows: the gold label. Columns: what the cascade decided.</CardDescription>
          </CardHeader>
          <CardContent><Confusion m={m} /></CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>By tier</CardTitle>
            <CardDescription>Who decided, and how often they were right.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="flex h-2 overflow-hidden rounded-full bg-muted" role="img" aria-label="Decisions by tier">
              {tiers.map((t) => (m.decided_by[t] ? <span key={t} className={tierColor[t]} style={{ width: `${(100 * m.decided_by[t]!) / m.n}%` }} /> : null))}
            </div>
            <Table>
              <TableHeader>
                <TableRow><TableHead>Tier</TableHead><TableHead className="text-right">Decided</TableHead><TableHead className="text-right">Accuracy</TableHead><TableHead className="text-right">False removals</TableHead><TableHead className="text-right">Missed</TableHead></TableRow>
              </TableHeader>
              <TableBody>
                {tiers.filter((t) => m.tiers[t]?.n).map((t) => (
                  <TableRow key={t}>
                    <TableCell className="flex items-center gap-1.5"><span className={cn("size-2 rounded-full", tierColor[t])} />{tierLabel[t]}</TableCell>
                    <TableCell className="text-right tabular-nums">{m.tiers[t].n}</TableCell>
                    <TableCell className="text-right tabular-nums">{t === "human" ? "–" : pct(m.tiers[t].accuracy)}</TableCell>
                    <TableCell className="text-right tabular-nums">{m.tiers[t].false_removes}</TableCell>
                    <TableCell className="text-right tabular-nums">{m.tiers[t].missed}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Context-flip comments</CardTitle>
            <CardDescription>Where seeing the parent changed the annotators' verdict.</CardDescription>
          </CardHeader>
          <CardContent>
            {m.flips.n ? (
              <dl className="grid grid-cols-2 gap-y-3 text-sm">
                <dt className="text-muted-foreground">Comments</dt><dd className="text-right tabular-nums">{m.flips.n} ({m.flips.toxic} toxic)</dd>
                <dt className="text-muted-foreground">Escalated</dt><dd className="text-right tabular-nums">{pct(m.flips.escalated)}</dd>
                <dt className="text-muted-foreground">Macro-F1, fast alone</dt>
                <dd className="text-right font-mono tabular-nums">{fmt(m.flips.macro_f1_fast_only, 3)} <span className="text-xs text-muted-foreground">{range(ci.flips_macro_f1_fast_only)}</span></dd>
                <dt className="text-muted-foreground">Macro-F1, cascade</dt>
                <dd className="text-right font-mono font-semibold tabular-nums">{fmt(m.flips.macro_f1_oracle, 3)} <span className="text-xs font-normal text-muted-foreground">{range(ci.flips_macro_f1_oracle)}</span></dd>
              </dl>
            ) : (
              <p className="text-sm text-muted-foreground">None in this split.</p>
            )}
          </CardContent>
        </Card>
      </div>

      <Items run={run} info={info} />
    </>
  );
}

function Confusion({ m }: { m: EvalMetrics }) {
  const cols: Action[] = ["remove", "review", "allow"];
  const cell = (gold: "toxic" | "not_toxic", action: Action) => {
    const n = m.confusion[gold][action];
    const correct = (gold === "toxic") === (action === "remove");
    const tone = action === "review" ? "bg-review/10" : correct ? "bg-allow/10" : n ? "bg-remove/12" : "";
    return <TableCell key={action} className={cn("text-center font-mono tabular-nums", tone)}>{n}</TableCell>;
  };
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Gold</TableHead>
          {cols.map((a) => <TableHead key={a} className="text-center"><ActionBadge action={a} /></TableHead>)}
        </TableRow>
      </TableHeader>
      <TableBody>
        <TableRow><TableCell className="font-medium">Toxic</TableCell>{cols.map((a) => cell("toxic", a))}</TableRow>
        <TableRow><TableCell className="font-medium">Not toxic</TableCell>{cols.map((a) => cell("not_toxic", a))}</TableRow>
      </TableBody>
    </Table>
  );
}

function Items({ run, info }: { run: EvalRun; info: Info | null }) {
  const [kind, setKind] = useState<Kind>("errors");
  const [items, setItems] = useState<EvalItem[]>([]);
  const [total, setTotal] = useState(0);
  const [open, setOpen] = useState<EvalItem | null>(null);

  const load = useCallback(async (offset: number) => {
    try {
      const r = await api<{ total: number; items: EvalItem[] }>(`/v1/eval/runs/${run.id}/items?kind=${kind}&limit=50&offset=${offset}`);
      setTotal(r.total);
      setItems((prev) => (offset ? [...prev, ...r.items] : r.items));
    } catch (e) {
      toast.error((e as Error).message);
    }
  }, [run.id, kind]);

  useEffect(() => void load(0), [load]);
  const label = useMemo(() => kinds.find((k) => k.value === kind)?.label, [kind]);

  return (
    <Card className="gap-0 py-0">
      <CardHeader className="border-b py-4">
        <CardTitle>Comments</CardTitle>
        <CardDescription>Browse the run's decisions; open one to see its path and how it compares to the label.</CardDescription>
        <ToggleGroup type="single" size="sm" variant="outline" value={kind} onValueChange={(v) => v && setKind(v as Kind)} className="mt-2 flex-wrap">
          {kinds.map((k) => (
            <ToggleGroupItem key={k.value} value={k.value} className="px-2.5 text-xs data-[state=on]:bg-primary data-[state=on]:text-primary-foreground">{k.label}</ToggleGroupItem>
          ))}
        </ToggleGroup>
      </CardHeader>
      <ScrollArea className="h-[28rem]">
        {items.length === 0 ? (
          <p className="p-8 text-center text-sm text-muted-foreground">No {label?.toLowerCase()} in this run.</p>
        ) : (
          <ul className="divide-y">
            {items.map((item) => (
              <li key={item.decision.decision_id}>
                <button type="button" onClick={() => setOpen(item)} className="flex w-full items-start gap-3 px-5 py-3 text-left hover:bg-muted/60">
                  <div className="flex w-56 shrink-0 flex-wrap gap-1">
                    <ActionBadge action={item.decision.action} />
                    <GoldBadge gold={item.gold} action={item.decision.action} />
                  </div>
                  <p className="line-clamp-2 flex-1 text-sm">{item.request.text}</p>
                  <span className="font-mono text-xs text-muted-foreground tabular-nums">
                    p {fmt(Math.max(0, ...item.decision.scores.map((s) => s.p_violation)))}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
        {items.length < total && (
          <div className="p-3 text-center">
            <Button variant="outline" size="sm" onClick={() => void load(items.length)}>Load more ({total - items.length} left)</Button>
          </div>
        )}
      </ScrollArea>
      <Dialog open={!!open} onOpenChange={(o) => !o && setOpen(null)}>
        <DialogContent className="max-h-[90vh] overflow-y-auto p-0 sm:max-w-4xl">
          <DialogTitle className="sr-only">Decision detail</DialogTitle>
          {open && (
            <Card className="gap-0 border-0 py-0 shadow-none ring-0">
              <DecisionDetail item={open} info={info} gold={{ label: open.gold, flip: open.flip }} />
            </Card>
          )}
        </DialogContent>
      </Dialog>
    </Card>
  );
}
