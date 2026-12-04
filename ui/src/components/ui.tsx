import clsx from "clsx";
import type { ButtonHTMLAttributes, ReactNode } from "react";
import type { Action, Tier } from "../types";

export const fmt = (x: number | null | undefined, digits = 2) =>
  x == null || Number.isNaN(x) ? "–" : Number(x).toFixed(digits);

export function Chip({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <span className={clsx("inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-semibold whitespace-nowrap", className ?? "bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300")}>
      {children}
    </span>
  );
}

const actionStyles: Record<Action, string> = {
  allow: "bg-emerald-50 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-300",
  remove: "bg-red-50 text-red-700 dark:bg-red-950 dark:text-red-300",
  review: "bg-amber-50 text-amber-800 dark:bg-amber-950 dark:text-amber-300",
};
export const ActionChip = ({ action }: { action: Action }) => <Chip className={actionStyles[action]}>{action}</Chip>;

export const tierLabel: Record<Tier, string> = { rule: "rule", fast: "fast tier", llm: "LLM", human: "human review" };
const tierStyles: Record<Tier, string> = {
  rule: "bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300",
  fast: "bg-blue-50 text-blue-700 dark:bg-blue-950 dark:text-blue-300",
  llm: "bg-violet-50 text-violet-700 dark:bg-violet-950 dark:text-violet-300",
  human: "bg-amber-50 text-amber-800 dark:bg-amber-950 dark:text-amber-300",
};
export const TierChip = ({ tier }: { tier: Tier }) => <Chip className={tierStyles[tier]}>{tierLabel[tier]}</Chip>;

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "default" | "primary" | "danger" | "ghost"; small?: boolean };

export function Button({ variant = "default", small, className, ...props }: ButtonProps) {
  return (
    <button
      type="button"
      {...props}
      className={clsx(
        "inline-flex items-center gap-1.5 rounded-md border font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50",
        "focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-blue-600",
        small ? "px-2.5 py-1 text-xs" : "px-3 py-1.5 text-sm",
        variant === "primary" && "border-blue-700 bg-blue-700 text-white hover:bg-blue-800 dark:border-blue-400 dark:bg-blue-400 dark:text-slate-950 dark:hover:bg-blue-300",
        variant === "default" && "border-slate-200 bg-white hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:hover:bg-slate-800",
        variant === "danger" && "border-slate-200 bg-white text-red-700 hover:bg-red-50 dark:border-slate-700 dark:bg-slate-900 dark:text-red-300 dark:hover:bg-red-950",
        variant === "ghost" && "border-transparent hover:bg-slate-100 dark:hover:bg-slate-800",
        className,
      )}
    />
  );
}

export function Panel({ children, className }: { children: ReactNode; className?: string }) {
  return <section className={clsx("rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900", className)}>{children}</section>;
}

export function SectionTitle({ children }: { children: ReactNode }) {
  return <h2 className="mb-2 text-xs font-semibold tracking-wide text-slate-500 uppercase dark:text-slate-400">{children}</h2>;
}

/** A horizontal bar for a score, with an optional threshold tick. */
export function Meter({ label, value, max, tick, text }: { label: string; value: number | null; max: number; tick?: number; text: string }) {
  const pct = (v: number) => Math.max(0, Math.min(100, (100 * v) / max));
  return (
    <div className="my-1.5 grid grid-cols-[150px_1fr_64px] items-center gap-3">
      <span className="text-xs text-slate-500 dark:text-slate-400">{label}</span>
      <div className="relative h-2.5 rounded-full bg-slate-200 dark:bg-slate-700" role="img" aria-label={`${label}: ${text}`}>
        <div className="absolute inset-y-0 left-0 rounded-full bg-blue-600 dark:bg-blue-400" style={{ width: `${pct(value ?? 0)}%` }} />
        {tick != null && (
          <div className="absolute -inset-y-1 w-0.5 bg-slate-900 dark:bg-slate-100" style={{ left: `calc(${pct(tick)}% - 1px)` }} title={`threshold ${fmt(tick, 3)}`} />
        )}
      </div>
      <span className="text-right text-sm tabular-nums">{text}</span>
    </div>
  );
}

export function Field({ label, hint, children }: { label: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <label className="flex flex-col gap-1">
      <span className="text-sm font-medium">{label}</span>
      {children}
      {hint && <span className="text-xs text-slate-500 dark:text-slate-400">{hint}</span>}
    </label>
  );
}

export const inputClass =
  "rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-sm dark:border-slate-700 dark:bg-slate-950 focus-visible:outline-2 focus-visible:outline-blue-600";
