import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import type { Action, Tier } from "@/types";

export const fmt = (x: number | null | undefined, digits = 2) =>
  x == null || Number.isNaN(x) ? "–" : Number(x).toFixed(digits);

const actionStyles: Record<Action, string> = {
  allow: "bg-allow/12 text-allow",
  remove: "bg-remove/12 text-remove",
  review: "bg-review/15 text-review",
};
export const actionLabel: Record<Action, string> = { allow: "Allowed", remove: "Removed", review: "Review" };

export function ActionBadge({ action, className }: { action: Action; className?: string }) {
  return <Badge variant="secondary" className={cn("font-semibold", actionStyles[action], className)}>{actionLabel[action]}</Badge>;
}

export const tierLabel: Record<Tier, string> = { rule: "Rule", fast: "Fast tier", llm: "LLM", human: "Human review" };
export const tierColor: Record<Tier, string> = {
  rule: "bg-muted-foreground",
  fast: "bg-tier-fast",
  llm: "bg-tier-llm",
  human: "bg-review",
};
const tierStyles: Record<Tier, string> = {
  rule: "",
  fast: "bg-tier-fast/12 text-tier-fast",
  llm: "bg-tier-llm/12 text-tier-llm",
  human: "bg-review/15 text-review",
};

export function TierBadge({ tier }: { tier: Tier }) {
  return <Badge variant="outline" className={cn("border-transparent font-medium", tierStyles[tier])}>{tierLabel[tier]}</Badge>;
}

/** A horizontal bar for a score, with an optional threshold tick. */
export function Meter({ label, value, max, tick, text }: { label: string; value: number | null; max: number; tick?: number | null; text: string }) {
  const pct = (v: number) => Math.max(0, Math.min(100, (100 * v) / max));
  return (
    <div className="grid grid-cols-[140px_1fr_56px] items-center gap-3 py-1">
      <span className="text-xs text-muted-foreground">{label}</span>
      <div className="relative h-2 rounded-full bg-muted" role="img" aria-label={`${label}: ${text}`}>
        <div className="absolute inset-y-0 left-0 rounded-full bg-primary/80" style={{ width: `${pct(value ?? 0)}%` }} />
        {tick != null && (
          <div className="absolute -inset-y-1 w-0.5 rounded bg-foreground" style={{ left: `calc(${pct(tick)}% - 1px)` }} title={`threshold ${fmt(tick, 3)}`} />
        )}
      </div>
      <span className="text-right font-mono text-xs tabular-nums">{text}</span>
    </div>
  );
}
