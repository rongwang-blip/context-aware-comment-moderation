import clsx from "clsx";
import { FileDown, RotateCcw, Save, Undo2 } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api, json } from "../api";
import { Button, Chip, Field, inputClass, Panel, SectionTitle } from "../components/ui";
import type { ConfigChange, ConfigView, RuntimeConfig } from "../types";

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

/** Shows the file's value next to a field when the live value differs from it. */
function FileHint({ live, file }: { live: unknown; file: unknown }) {
  return same(live, file) ? null : <span className="text-amber-700 dark:text-amber-300">config file: {String(file)}</span>;
}

function NumberInput({ value, onChange, min, max, step = 0.01 }: { value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number }) {
  return (
    <input
      type="number"
      className={inputClass}
      value={Number.isNaN(value) ? "" : value}
      min={min}
      max={max}
      step={step}
      onChange={(e) => onChange(e.target.value === "" ? NaN : Number(e.target.value))}
    />
  );
}

export default function ConfigPage({ connected, onApplied }: { connected: boolean; onApplied: () => void }) {
  const [view, setView] = useState<ConfigView | null>(null);
  const [draft, setDraft] = useState<RuntimeConfig | null>(null);
  const [history, setHistory] = useState<ConfigChange[]>([]);
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async (next?: ConfigView) => {
    try {
      const v = next ?? (await api<ConfigView>("/v1/config"));
      setView(v);
      setDraft(structuredClone(v.effective));
      setHistory((await api<{ items: ConfigChange[] }>("/v1/config/history?limit=10")).items);
    } catch (e) {
      setMessage({ ok: false, text: (e as Error).message });
    }
  }, []);

  useEffect(() => void load(), [load, connected]);

  const dirty = useMemo(() => !!view && !!draft && !same(view.effective, draft), [view, draft]);
  const invalid = useMemo(() => {
    if (!draft) return "";
    const problems: string[] = [];
    for (const [name, t] of Object.entries(draft.tasks)) {
      if (!(t.decision_threshold >= 0 && t.decision_threshold <= 1)) problems.push(`${name}: decision threshold must be 0–1`);
      if (!(t.escalation_threshold >= 0)) problems.push(`${name}: escalation threshold must be ≥ 0`);
      if (!/^[a-z0-9_]+$/.test(t.reason)) problems.push(`${name}: reason key must be lowercase letters, digits or _`);
    }
    if (!(draft.context_weight >= 0 && draft.context_weight <= 10)) problems.push("context weight must be 0–10");
    if (!(draft.human.uncertainty_threshold >= 0 && draft.human.uncertainty_threshold <= 0.5)) problems.push("uncertainty threshold must be 0–0.5");
    return problems.join("; ");
  }, [draft]);

  async function run(label: string, call: () => Promise<ConfigView>, confirmText?: string) {
    if (confirmText && !confirm(confirmText)) return;
    setBusy(true);
    setMessage(null);
    try {
      const v = await call();
      await load(v);
      onApplied();
      const restart = v.restart_needed?.length ? ` Restart to apply: ${v.restart_needed.join(", ")}.` : "";
      setMessage({ ok: true, text: `${label}. Now running configuration ${v.revision}.${restart}` });
    } catch (e) {
      setMessage({ ok: false, text: (e as Error).message });
    } finally {
      setBusy(false);
    }
  }

  if (!view || !draft) {
    return <Panel className="p-8 text-center text-sm text-slate-500">{message?.text ?? "Loading configuration…"}</Panel>;
  }
  const file = view.file;
  const set = (patch: Partial<RuntimeConfig>) => setDraft({ ...draft, ...patch });
  const setTask = (name: string, patch: Partial<RuntimeConfig["tasks"][string]>) =>
    setDraft({ ...draft, tasks: { ...draft.tasks, [name]: { ...draft.tasks[name], ...patch } } });

  return (
    <div className="mx-auto flex max-w-5xl flex-col gap-4">
      <Panel className="flex flex-wrap items-center gap-3 p-4">
        <div className="flex flex-col gap-1">
          <div className="flex items-center gap-2">
            <h2 className="text-base font-semibold">Live configuration</h2>
            <Chip className={view.source === "override" ? "bg-amber-50 text-amber-800 dark:bg-amber-950 dark:text-amber-300" : undefined}>
              {view.source === "override" ? `edited here ${view.updated_at ?? ""}` : "from the config file"}
            </Chip>
            <Chip>revision {view.revision}</Chip>
          </div>
          <p className="text-xs text-slate-500">
            Changes apply to the next comments without a restart and are saved in the database. Each decision records the revision it was made with.
            {view.config_path && <> File: <code>{view.config_path}</code></>}
          </p>
        </div>
        <span className="flex-1" />
        <Button variant="primary" disabled={!dirty || !!invalid || busy} onClick={() => run("Saved", () => api("/v1/config", { method: "PUT", ...json(draft) }))}>
          <Save size={15} aria-hidden /> Save
        </Button>
        <Button disabled={!dirty || busy} onClick={() => setDraft(structuredClone(view.effective))}><Undo2 size={15} aria-hidden /> Discard</Button>
        <Button disabled={view.source !== "override" || busy} onClick={() => run("Reset to the config file", () => api("/v1/config/reset", { method: "POST" }), "Drop the edits made here and use the config file's values?")}>
          <RotateCcw size={15} aria-hidden /> Reset to file
        </Button>
        <Button disabled={busy} onClick={() => run("Reloaded the config file", () => api("/v1/config/reload", { method: "POST" }))} title="Re-read the config file from disk; edits made here still take precedence">
          <FileDown size={15} aria-hidden /> Reload file
        </Button>
      </Panel>

      {(message || invalid) && (
        <p role="status" className={clsx("rounded-lg px-3 py-2 text-sm", message?.ok && !invalid ? "bg-emerald-50 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-200" : "bg-red-50 text-red-800 dark:bg-red-950 dark:text-red-200")}>
          {invalid || message?.text}
        </p>
      )}

      <Panel className="p-4">
        <SectionTitle>Routing: which comments go past the fast tier</SectionTitle>
        <div className="grid gap-4 md:grid-cols-2">
          <Field label="Policy" hint={<FileHint live={draft.routing_policy} file={file.routing_policy} />}>
            <select className={inputClass} value={draft.routing_policy} onChange={(e) => set({ routing_policy: e.target.value as RuntimeConfig["routing_policy"] })}>
              <option value="confidence_only">Confidence only: escalate what the classifier is unsure of</option>
              <option value="confidence_plus_context" disabled={!view.has_context_model}>
                Confidence + context{view.has_context_model ? "" : " (no context model loaded)"}
              </option>
            </select>
          </Field>
          <Field label="Context weight" hint={<>score = (1 − confidence) + weight × context sensitivity. <FileHint live={draft.context_weight} file={file.context_weight} /></>}>
            <NumberInput value={draft.context_weight} min={0} max={10} step={0.05} onChange={(v) => set({ context_weight: v })} />
          </Field>
        </div>
      </Panel>

      {Object.entries(draft.tasks).map(([name, task]) => (
        <Panel key={name} className="p-4">
          <SectionTitle>Task: {name}</SectionTitle>
          <div className="grid gap-4 md:grid-cols-3">
            <Field label="Escalation threshold" hint={<>Escalate when the score is at least this. Higher escalates less. <FileHint live={task.escalation_threshold} file={file.tasks[name]?.escalation_threshold} /></>}>
              <NumberInput value={task.escalation_threshold} min={0} step={0.01} onChange={(v) => setTask(name, { escalation_threshold: v })} />
            </Field>
            <Field label="Decision threshold" hint={<>The fast tier removes at P(violation) ≥ this. <FileHint live={task.decision_threshold} file={file.tasks[name]?.decision_threshold} /></>}>
              <NumberInput value={task.decision_threshold} min={0} max={1} step={0.01} onChange={(v) => setTask(name, { decision_threshold: v })} />
            </Field>
            <Field label="Reason key" hint={<>Used for removals and reports, e.g. harassment. <FileHint live={task.reason} file={file.tasks[name]?.reason} /></>}>
              <input className={inputClass} value={task.reason} onChange={(e) => setTask(name, { reason: e.target.value })} />
            </Field>
          </div>
        </Panel>
      ))}

      <Panel className="p-4">
        <SectionTitle>Human review and demo</SectionTitle>
        <div className="grid gap-4 md:grid-cols-3">
          <Field label="LLM uncertainty threshold" hint={<>An LLM verdict at least this unsure (0–0.5) goes to review. <FileHint live={draft.human.uncertainty_threshold} file={file.human.uncertainty_threshold} /></>}>
            <NumberInput value={draft.human.uncertainty_threshold} min={0} max={0.5} step={0.01} onChange={(v) => set({ human: { ...draft.human, uncertainty_threshold: v } })} />
          </Field>
          <Field label="When the LLM tier is unavailable" hint={<FileHint live={draft.human.on_llm_unavailable} file={file.human.on_llm_unavailable} />}>
            <select className={inputClass} value={draft.human.on_llm_unavailable} onChange={(e) => set({ human: { ...draft.human, on_llm_unavailable: e.target.value as "review" | "allow" } })}>
              <option value="review">Send escalated comments to review</option>
              <option value="allow">Allow escalated comments</option>
            </select>
          </Field>
          <Field label="Demo comments" hint={<>The Moderation page's “Load demo comments”. <FileHint live={draft.demo_replay} file={file.demo_replay} /></>}>
            <label className="flex items-center gap-2 py-1.5 text-sm">
              <input type="checkbox" checked={draft.demo_replay} onChange={(e) => set({ demo_replay: e.target.checked })} /> Enabled
            </label>
          </Field>
        </div>
      </Panel>

      <div className="grid gap-4 md:grid-cols-2">
        <Panel className="p-4">
          <SectionTitle>Needs a restart (edit the config file)</SectionTitle>
          <pre className="overflow-x-auto text-xs whitespace-pre-wrap text-slate-600 dark:text-slate-300">{JSON.stringify(view.restart_only, null, 2)}</pre>
        </Panel>
        <Panel className="p-4">
          <SectionTitle>Recent changes</SectionTitle>
          {history.length === 0 ? (
            <p className="text-sm text-slate-500">No changes yet.</p>
          ) : (
            <ul className="divide-y divide-slate-100 text-sm dark:divide-slate-800">
              {history.map((h) => (
                <li key={`${h.at}-${h.revision}-${h.action}`} className="flex items-center gap-2 py-1.5">
                  <Chip>{h.action}</Chip>
                  <code className="text-xs">{h.revision}</code>
                  <span className="ml-auto text-xs text-slate-500 tabular-nums">{h.at}</span>
                </li>
              ))}
            </ul>
          )}
        </Panel>
      </div>
    </div>
  );
}
