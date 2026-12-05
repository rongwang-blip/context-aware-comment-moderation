import { FileDown, RotateCcw, Save, Undo2 } from "lucide-react";
import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { toast } from "sonner";
import { api, json } from "@/api";
import {
  AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription, AlertDialogFooter,
  AlertDialogHeader, AlertDialogTitle, AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Switch } from "@/components/ui/switch";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { cn } from "@/lib/utils";
import type { ConfigChange, ConfigView, RuntimeConfig } from "@/types";

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

function Field({ id, label, hint, live, file, children }: { id: string; label: string; hint: ReactNode; live: unknown; file: unknown; children: ReactNode }) {
  const differs = !same(live, file);
  return (
    <div className="space-y-2">
      <div className="flex items-center gap-2">
        <Label htmlFor={id}>{label}</Label>
        {differs && <Badge variant="outline" className="border-review/40 text-review">file: {String(file)}</Badge>}
      </div>
      {children}
      <p className="text-xs text-muted-foreground">{hint}</p>
    </div>
  );
}

function NumberField({ id, value, onChange, min, max, step = 0.01 }: { id: string; value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number }) {
  return (
    <Input id={id} type="number" inputMode="decimal" className="font-mono" value={Number.isNaN(value) ? "" : value}
      min={min} max={max} step={step} onChange={(e) => onChange(e.target.value === "" ? NaN : Number(e.target.value))} />
  );
}

function validate(draft: RuntimeConfig): string[] {
  const problems: string[] = [];
  for (const [name, t] of Object.entries(draft.tasks)) {
    if (!(t.decision_threshold >= 0 && t.decision_threshold <= 1)) problems.push(`${name}: the decision threshold must be between 0 and 1`);
    if (!(t.escalation_threshold >= 0)) problems.push(`${name}: the escalation threshold must be 0 or more`);
    if (!/^[a-z0-9_]+$/.test(t.reason)) problems.push(`${name}: the reason key must be lowercase letters, digits or _`);
  }
  if (!(draft.context_weight >= 0 && draft.context_weight <= 10)) problems.push("The context weight must be between 0 and 10");
  if (!(draft.human.uncertainty_threshold >= 0 && draft.human.uncertainty_threshold <= 0.5)) problems.push("The uncertainty threshold must be between 0 and 0.5");
  return problems;
}

export default function ConfigPage({ connected, onApplied }: { connected: boolean; onApplied: () => void }) {
  const [view, setView] = useState<ConfigView | null>(null);
  const [draft, setDraft] = useState<RuntimeConfig | null>(null);
  const [history, setHistory] = useState<ConfigChange[]>([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const load = useCallback(async (next?: ConfigView) => {
    try {
      const v = next ?? (await api<ConfigView>("/v1/config"));
      setView(v);
      setDraft(structuredClone(v.effective));
      setHistory((await api<{ items: ConfigChange[] }>("/v1/config/history?limit=10")).items);
      setError("");
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  useEffect(() => void load(), [load, connected]);

  const dirty = useMemo(() => !!view && !!draft && !same(view.effective, draft), [view, draft]);
  const problems = useMemo(() => (draft ? validate(draft) : []), [draft]);

  async function run(label: string, call: () => Promise<ConfigView>) {
    setBusy(true);
    try {
      const v = await call();
      await load(v);
      onApplied();
      toast.success(`${label}: now running configuration ${v.revision}`, {
        description: v.restart_needed?.length ? `Restart to apply: ${v.restart_needed.join(", ")}` : undefined,
      });
    } catch (e) {
      toast.error((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  if (error && !view) return <Card><CardContent className="py-10 text-center text-sm text-destructive">{error}</CardContent></Card>;
  if (!view || !draft) return <div className="mx-auto max-w-5xl space-y-4"><Skeleton className="h-24" /><Skeleton className="h-40" /><Skeleton className="h-40" /></div>;

  const file = view.file;
  const set = (patch: Partial<RuntimeConfig>) => setDraft({ ...draft, ...patch });
  const setTask = (name: string, patch: Partial<RuntimeConfig["tasks"][string]>) =>
    setDraft({ ...draft, tasks: { ...draft.tasks, [name]: { ...draft.tasks[name], ...patch } } });
  const restartRows = Object.entries(view.restart_only).flatMap(([k, v]) =>
    v && typeof v === "object" ? Object.entries(v as Record<string, unknown>).map(([k2, v2]) => [`${k}.${k2}`, v2] as const) : [[k, v] as const],
  );

  return (
    <div className="mx-auto flex max-w-5xl flex-col gap-5">
      <Card className="sticky top-16 z-20 py-4 shadow-sm">
        <CardContent className="flex flex-wrap items-center gap-3 px-5">
          <div className="min-w-0 flex-1 space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="text-base font-semibold">Live configuration</h1>
              <Badge variant={view.source === "override" ? "default" : "secondary"}>
                {view.source === "override" ? "edited here" : "from the config file"}
              </Badge>
              <Badge variant="outline" className="font-mono">rev {view.revision}</Badge>
              {dirty && <Badge variant="outline" className="border-review/50 text-review">unsaved changes</Badge>}
            </div>
            <p className="truncate text-xs text-muted-foreground">
              Applies to the next comments without a restart, and is saved in the database.
              {view.updated_at && ` Edited ${new Date(view.updated_at).toLocaleString()}.`}
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button variant="ghost" size="sm" disabled={!dirty || busy} onClick={() => setDraft(structuredClone(view.effective))}>
              <Undo2 /> Discard
            </Button>
            <AlertDialog>
              <AlertDialogTrigger asChild>
                <Button variant="outline" size="sm" disabled={view.source !== "override" || busy}><RotateCcw /> Reset to file</Button>
              </AlertDialogTrigger>
              <AlertDialogContent>
                <AlertDialogHeader>
                  <AlertDialogTitle>Reset to the config file?</AlertDialogTitle>
                  <AlertDialogDescription>The edits made here are dropped and the values in {view.config_path ?? "the config file"} apply again.</AlertDialogDescription>
                </AlertDialogHeader>
                <AlertDialogFooter>
                  <AlertDialogCancel>Cancel</AlertDialogCancel>
                  <AlertDialogAction onClick={() => run("Reset", () => api("/v1/config/reset", { method: "POST" }))}>Reset</AlertDialogAction>
                </AlertDialogFooter>
              </AlertDialogContent>
            </AlertDialog>
            <Button variant="outline" size="sm" disabled={busy} onClick={() => run("Reloaded the file", () => api("/v1/config/reload", { method: "POST" }))}
              title="Re-read the config file from disk; edits made here still take precedence">
              <FileDown /> Reload file
            </Button>
            <Button size="sm" disabled={!dirty || problems.length > 0 || busy} onClick={() => run("Saved", () => api("/v1/config", { method: "PUT", ...json(draft) }))}>
              <Save /> Save
            </Button>
          </div>
          {problems.length > 0 && (
            <ul className="w-full list-disc rounded-md bg-destructive/10 py-2 pr-3 pl-7 text-sm text-destructive" role="alert">
              {problems.map((p) => <li key={p}>{p}</li>)}
            </ul>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Routing</CardTitle>
          <CardDescription>Which comments go past the fast tier to the LLM. Escalation score = (1 − confidence) + weight × context sensitivity.</CardDescription>
        </CardHeader>
        <CardContent className="grid gap-6 md:grid-cols-2">
          <Field id="policy" label="Policy" hint={view.has_context_model ? "Confidence + context also escalates comments whose verdict likely depends on the parent." : "Confidence + context needs a context model, and none is loaded."} live={draft.routing_policy} file={file.routing_policy}>
            <Select value={draft.routing_policy} onValueChange={(v) => set({ routing_policy: v as RuntimeConfig["routing_policy"] })}>
              <SelectTrigger id="policy" className="w-full"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="confidence_only">Confidence only</SelectItem>
                <SelectItem value="confidence_plus_context" disabled={!view.has_context_model}>Confidence + context</SelectItem>
              </SelectContent>
            </Select>
          </Field>
          <Field id="weight" label="Context weight" hint="How much context sensitivity adds to the score. 0 is confidence only." live={draft.context_weight} file={file.context_weight}>
            <NumberField id="weight" value={draft.context_weight} min={0} max={10} step={0.05} onChange={(v) => set({ context_weight: v })} />
          </Field>
        </CardContent>
      </Card>

      <LLMCard view={view} value={draft.llm_profile} onChange={(v) => set({ llm_profile: v })} />

      {Object.entries(draft.tasks).map(([name, task]) => (
        <Card key={name}>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">Task <Badge variant="secondary" className="font-mono">{name}</Badge></CardTitle>
            <CardDescription>Thresholds for this task's fast-tier classifier.</CardDescription>
          </CardHeader>
          <CardContent className="grid gap-6 md:grid-cols-3">
            <Field id={`${name}-esc`} label="Escalation threshold" hint="Escalate at a score of at least this. Higher escalates fewer comments." live={task.escalation_threshold} file={file.tasks[name]?.escalation_threshold}>
              <NumberField id={`${name}-esc`} value={task.escalation_threshold} min={0} onChange={(v) => setTask(name, { escalation_threshold: v })} />
            </Field>
            <Field id={`${name}-dec`} label="Decision threshold" hint="The fast tier removes at P(violation) ≥ this." live={task.decision_threshold} file={file.tasks[name]?.decision_threshold}>
              <NumberField id={`${name}-dec`} value={task.decision_threshold} min={0} max={1} onChange={(v) => setTask(name, { decision_threshold: v })} />
            </Field>
            <Field id={`${name}-reason`} label="Reason key" hint="Used for removals and reports, e.g. harassment." live={task.reason} file={file.tasks[name]?.reason}>
              <Input id={`${name}-reason`} className="font-mono" value={task.reason} onChange={(e) => setTask(name, { reason: e.target.value })} />
            </Field>
          </CardContent>
        </Card>
      ))}

      <Card>
        <CardHeader>
          <CardTitle>Human review and demo</CardTitle>
          <CardDescription>When an LLM verdict counts as unsure, and what happens when the LLM can't answer.</CardDescription>
        </CardHeader>
        <CardContent className="grid gap-6 md:grid-cols-3">
          <Field id="uncertainty" label="LLM uncertainty threshold" hint="A verdict at least this unsure (0 to 0.5) goes to review." live={draft.human.uncertainty_threshold} file={file.human.uncertainty_threshold}>
            <NumberField id="uncertainty" value={draft.human.uncertainty_threshold} min={0} max={0.5} onChange={(v) => set({ human: { ...draft.human, uncertainty_threshold: v } })} />
          </Field>
          <Field id="unavailable" label="When the LLM is unavailable" hint="Off, failing or timing out. Never removes." live={draft.human.on_llm_unavailable} file={file.human.on_llm_unavailable}>
            <Select value={draft.human.on_llm_unavailable} onValueChange={(v) => set({ human: { ...draft.human, on_llm_unavailable: v as "review" | "allow" } })}>
              <SelectTrigger id="unavailable" className="w-full"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="review">Send to review</SelectItem>
                <SelectItem value="allow">Allow</SelectItem>
              </SelectContent>
            </Select>
          </Field>
          <Field id="demo" label="Demo comments" hint="The Moderation page's “Load demo” button." live={draft.demo_replay} file={file.demo_replay}>
            <div className="flex h-8 items-center gap-2">
              <Switch id="demo" checked={draft.demo_replay} onCheckedChange={(v) => set({ demo_replay: v })} />
              <span className="text-sm">{draft.demo_replay ? "Enabled" : "Disabled"}</span>
            </div>
          </Field>
        </CardContent>
      </Card>

      <div className="grid gap-5 md:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Needs a restart</CardTitle>
            <CardDescription>Edit the config file, then restart the service.</CardDescription>
          </CardHeader>
          <CardContent>
            <Table>
              <TableBody>
                {restartRows.map(([k, v]) => (
                  <TableRow key={k}>
                    <TableCell className="py-1.5 font-mono text-xs text-muted-foreground">{k}</TableCell>
                    <TableCell className="max-w-64 truncate py-1.5 font-mono text-xs" title={String(v)}>{v === null ? "–" : String(v)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Recent changes</CardTitle>
            <CardDescription>Every decision records the revision it was made under.</CardDescription>
          </CardHeader>
          <CardContent>
            {history.length === 0 ? (
              <p className="text-sm text-muted-foreground">No changes yet.</p>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow><TableHead>Change</TableHead><TableHead>Revision</TableHead><TableHead className="text-right">When</TableHead></TableRow>
                </TableHeader>
                <TableBody>
                  {history.map((h) => (
                    <TableRow key={`${h.at}-${h.revision}-${h.action}`} className={cn(h.revision === view.revision && "bg-muted/50")}>
                      <TableCell><Badge variant="secondary">{h.action}</Badge></TableCell>
                      <TableCell className="font-mono text-xs">{h.revision}</TableCell>
                      <TableCell className="text-right text-xs text-muted-foreground tabular-nums">{new Date(h.at).toLocaleString()}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

function LLMCard({ view, value, onChange }: { view: ConfigView; value: string; onChange: (v: string) => void }) {
  const profiles = view.llm_profiles;
  const selected = profiles.find((p) => p.name === value);
  const optionRows = selected ? Object.entries(selected.options).filter(([k]) => k !== "model") : [];
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">LLM tier</CardTitle>
        <CardDescription>
          The model that judges escalated comments. Switching applies to new comments; comments already with the LLM
          finish on the model they started with. Every decision records the model it used.
        </CardDescription>
      </CardHeader>
      <CardContent className="grid gap-6 md:grid-cols-2">
        {view.llm_problem && (
          <p className="rounded-md bg-destructive/10 px-3 py-2 text-sm text-destructive md:col-span-2" role="alert">
            Started with the LLM tier off: {view.llm_problem}
          </p>
        )}
        <Field id="llm-profile" label="Model"
          hint={profiles.length ? "Profiles come from [[llm.profiles]] in the config; their files are read at startup." : "No profiles in the config: add [[llm.profiles]] (llm/README.md)."}
          live={value} file={view.file.llm_profile}>
          <Select value={value} onValueChange={onChange}>
            <SelectTrigger id="llm-profile" className="w-full"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="disabled">Disabled: escalations go to human review</SelectItem>
              {profiles.map((p) => (
                <SelectItem key={p.name} value={p.name} disabled={!p.available}>
                  {p.label}{!p.available && " (unavailable)"}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>
        <div className="space-y-2 text-sm">
          {selected ? (
            <>
              <div className="flex flex-wrap items-center gap-2">
                <code className="rounded bg-muted px-1.5 py-0.5 text-xs">{selected.model || selected.name}</code>
                {selected.external ? (
                  <Badge variant="outline" className="border-review/40 text-review">external API · demo comments off</Badge>
                ) : (
                  <Badge variant="secondary">local</Badge>
                )}
              </div>
              {selected.file && <p className="truncate font-mono text-xs text-muted-foreground" title={selected.file}>{selected.file}</p>}
              {optionRows.length > 0 && (
                <Table>
                  <TableBody>
                    {optionRows.map(([k, v]) => (
                      <TableRow key={k}>
                        <TableCell className="py-1 font-mono text-xs text-muted-foreground">{k}</TableCell>
                        <TableCell className="max-w-56 truncate py-1 font-mono text-xs" title={typeof v === "object" ? JSON.stringify(v) : String(v)}>
                          {typeof v === "object" ? JSON.stringify(v) : String(v)}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              )}
              <p className="text-xs text-muted-foreground">Inference settings come from the profile file and aren't edited here. Credentials stay on the server.</p>
            </>
          ) : (
            <p className="text-muted-foreground">
              {value === "disabled" ? "No LLM: every escalated comment goes to human review." : `Unknown profile ${value}`}
            </p>
          )}
          {profiles.filter((p) => !p.available).map((p) => (
            <p key={p.name} className="text-xs text-destructive">{p.label} is unavailable: {p.error}</p>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}
