import { ImageIcon, Loader2 } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { toast } from "sonner";
import { api } from "@/api";
import { fmt } from "@/components/common";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import type { Experiments, Info } from "@/types";

const pct = (x: number | null | undefined) => (x == null ? "–" : `${(100 * x).toFixed(1)}%`);

/** Offline experiment results: LLM run progress with live LLM-only scores, and the result figures. */
export default function ExperimentsPage({ info }: { info: Info | null }) {
  const [data, setData] = useState<Experiments | null>(null);
  const [open, setOpen] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      setData(await api<Experiments>("/v1/experiments"));
    } catch (e) {
      toast.error((e as Error).message);
    }
  }, []);

  const running = data?.llm_runs.some((r) => r.running) ?? false;
  useEffect(() => {
    if (!info?.evaluation.enabled) return;
    void refresh();
    const timer = setInterval(() => void refresh(), running ? 3000 : 15000);
    return () => clearInterval(timer);
  }, [refresh, running, info?.evaluation.enabled]);

  if (info && !info.evaluation.enabled) {
    return (
      <Card className="mx-auto max-w-2xl">
        <CardHeader>
          <CardTitle>Experiments are off</CardTitle>
          <CardDescription>Set <code>evaluation = true</code> under <code>[service]</code> and restart; it's for research, not production.</CardDescription>
        </CardHeader>
      </Card>
    );
  }

  return (
    <div className="mx-auto flex max-w-7xl flex-col gap-5">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            LLM runs {running && <Badge variant="outline" className="gap-1"><Loader2 className="size-3 animate-spin" /> running</Badge>}
          </CardTitle>
          <CardDescription>
            Each run judges every comment of a split with one model and context condition (<code>python -m llm.run</code>).
            Scores are the LLM alone against the gold labels, on the comments done so far. They're scored only here: the
            runs themselves never see labels.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {!data ? (
            <p className="text-sm text-muted-foreground">Loading…</p>
          ) : data.llm_runs.length === 0 ? (
            <p className="text-sm text-muted-foreground">No LLM runs yet. See Docs → Experiments → Running the LLM experiments.</p>
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Model</TableHead>
                  <TableHead>Split</TableHead>
                  <TableHead>Context</TableHead>
                  <TableHead className="w-56">Progress</TableHead>
                  <TableHead className="text-right">Macro-F1</TableHead>
                  <TableHead className="text-right">Toxic recall</TableHead>
                  <TableHead className="text-right">False pos.</TableHead>
                  <TableHead className="text-right">Flip macro-F1</TableHead>
                  <TableHead className="text-right">Tokens / comment</TableHead>
                  <TableHead className="text-right">No prob.</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.llm_runs.map((r) => {
                  const share = r.total ? r.done / r.total : 0;
                  return (
                    <TableRow key={`${r.model}/${r.split}/${r.condition}`}>
                      <TableCell className="font-mono text-xs">{r.model}</TableCell>
                      <TableCell><Badge variant={r.split === "test" ? "default" : "secondary"}>{r.split}</Badge></TableCell>
                      <TableCell>{r.condition === "parent" ? "with parent" : "comment only"}</TableCell>
                      <TableCell>
                        <div className="flex items-center gap-2">
                          <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
                            <div className={`h-full rounded-full ${share >= 1 ? "bg-allow" : "bg-primary"}`} style={{ width: `${100 * share}%` }} />
                          </div>
                          <span className="w-24 text-right text-xs tabular-nums text-muted-foreground">
                            {r.done}/{r.total ?? "?"} {r.running && <Loader2 className="inline size-3 animate-spin" aria-label="running" />}
                          </span>
                        </div>
                      </TableCell>
                      <TableCell className="text-right font-mono tabular-nums">{fmt(r.macro_f1, 3)}</TableCell>
                      <TableCell className="text-right tabular-nums">
                        {pct(r.toxic_recall)} <span className="text-xs text-muted-foreground">({r.toxic_seen ?? 0} toxic)</span>
                      </TableCell>
                      <TableCell className="text-right tabular-nums">{r.false_positives ?? "–"}</TableCell>
                      <TableCell className="text-right font-mono tabular-nums">{fmt(r.flip_macro_f1, 3)}</TableCell>
                      <TableCell className="text-right tabular-nums">{r.tokens_per_comment ? Math.round(r.tokens_per_comment) : "–"}</TableCell>
                      <TableCell className="text-right tabular-nums">{r.p_missing ?? "–"}</TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Figures</CardTitle>
          <CardDescription>
            From <code>results/figures/</code>: regenerate with <code>python -m modcascade.eval.frontier</code>,{" "}
            <code>modcascade.eval.human_tier</code> (see Docs → Experiments). Click one to enlarge.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {!data?.figures.length ? (
            <p className="text-sm text-muted-foreground">No figures yet.</p>
          ) : (
            <div className="grid gap-4 md:grid-cols-2">
              {data.figures.map((f) => (
                <button key={f.file} type="button" onClick={() => setOpen(f.file)}
                  className="group overflow-hidden rounded-lg border text-left transition-colors hover:border-primary/50">
                  <img src={`/results-figures/${f.file}?v=${f.updated}`} alt={f.name} className="w-full bg-white" loading="lazy" />
                  <div className="flex items-center gap-2 border-t px-3 py-2 text-xs">
                    <ImageIcon className="size-3.5 text-muted-foreground" aria-hidden />
                    <span className="truncate font-mono">{f.name}</span>
                    <span className="ml-auto shrink-0 text-muted-foreground">{new Date(f.updated * 1000).toLocaleString()}</span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      <Dialog open={!!open} onOpenChange={(o) => !o && setOpen(null)}>
        <DialogContent className="sm:max-w-5xl">
          <DialogTitle className="font-mono text-sm">{open}</DialogTitle>
          {open && <img src={`/results-figures/${open}`} alt={open} className="w-full rounded bg-white" />}
        </DialogContent>
      </Dialog>
    </div>
  );
}
