// Mirrors src/modcascade/common/contract.py and the service's JSON responses.

export type Action = "allow" | "remove" | "review";
export type Tier = "rule" | "fast" | "llm" | "human";
export type Route = "allow" | "remove" | "escalate";

export interface ModerationRequest {
  comment_id: string;
  text: string;
  has_media: boolean;
  parent_text: string | null;
  thread: { title: string | null; url: string | null } | null;
  prior_comments: string[];
}

export interface TaskScore {
  task: string;
  p_violation: number;
  confidence: number;
  context_sensitivity: number | null;
  escalation_score: number;
  route: Route;
  decision_threshold: number | null;
  escalation_threshold: number | null;
  context_weight: number | null;
}

export interface LLMVerdict {
  task: string;
  violates: boolean;
  p_violation: number | null;
  agreement: number | null;
  reasoning: string;
  model: string;
  prompt_tokens: number;
  completion_tokens: number;
  error: string | null;
}

export interface Decision {
  decision_id: string;
  comment_id: string;
  action: Action;
  reason: string | null;
  decided_by: Tier;
  explanation: string | null;
  scores: TaskScore[];
  llm: LLMVerdict[];
  latency_ms: number;
  model_versions: Record<string, string>;
  created_at: string;
}

export interface Item {
  request: ModerationRequest;
  decision: Decision;
}

export interface Info {
  versions: Record<string, string>;
  tasks: { name: string; reason: string; decision_threshold: number; escalation_threshold: number }[];
  routing: { policy: string; context_weight: number };
  human: HumanSettings;
  llm_enabled: boolean;
  store: { persistent: boolean; count: number };
  demo: { enabled: boolean; running: boolean; blocked: string | null };
  llm: ActiveLLM | null;
  evaluation: { enabled: boolean; running: string | null };
}

export interface ActiveLLM {
  profile: string;
  label: string;
  model: string;
  external: boolean;
}

export interface LLMProfile {
  name: string;
  label: string;
  model: string;
  external: boolean;
  available: boolean;
  error: string | null;
  file: string | null;
  factory: string | null;
  options: Record<string, unknown>;
}

export interface HumanSettings {
  uncertainty_threshold: number;
  on_llm_unavailable: "review" | "allow";
}

export interface TaskRuntime {
  reason: string;
  decision_threshold: number;
  escalation_threshold: number;
}

export interface RuntimeConfig {
  tasks: Record<string, TaskRuntime>;
  routing_policy: "confidence_only" | "confidence_plus_context";
  context_weight: number;
  human: HumanSettings;
  demo_replay: boolean;
  llm_profile: string;
}

export interface ConfigView {
  effective: RuntimeConfig;
  file: RuntimeConfig;
  source: "file" | "override";
  updated_at: string | null;
  revision: string;
  config_path: string | null;
  has_context_model: boolean;
  llm_profiles: LLMProfile[];
  llm_problem: string | null;
  restart_only: Record<string, unknown>;
  restart_needed?: string[];
}

export interface ConfigChange {
  at: string;
  action: string;
  revision: string;
  runtime: RuntimeConfig;
}

export interface TierRow {
  n: number;
  accuracy: number | null;
  false_removes: number;
  missed: number;
}

export interface EvalMetrics {
  n: number;
  toxic: number;
  escalated: number;
  escalation_rate: number;
  llm_calls: number;
  llm_tokens_per_comment: number;
  review: number;
  review_rate: number;
  decided_by: Partial<Record<Tier, number>>;
  confusion: { toxic: Record<Action, number>; not_toxic: Record<Action, number> };
  auto: { coverage: number; accuracy: number | null; macro_f1: number | null };
  macro_f1_fast_only: number;
  macro_f1_oracle: number;
  fast_errors: number;
  fast_errors_escalated: number | null;
  context_errors_escalated: number | null;
  tiers: Record<Tier, TierRow>;
  flips: { n: number; toxic?: number; macro_f1_fast_only?: number; macro_f1_oracle?: number; escalated?: number };
  latency_ms_median: number;
  // Bootstrap intervals; absent on runs made before they existed
  ci?: Partial<Record<
    "macro_f1_oracle" | "macro_f1_fast_only" | "macro_f1_gain" | "auto_accuracy" | "escalation_rate" |
    "fast_errors_escalated" | "context_errors_escalated" | "flips_macro_f1_oracle" | "flips_macro_f1_fast_only",
    [number, number] | null
  >>;
  ci_level?: number;
  bootstrap_resamples?: number;
}

export interface EvalRun {
  id: string;
  created_at: string;
  dataset: string;
  split: "train" | "validation" | "test";
  status: "running" | "done" | "failed" | "cancelled" | "interrupted";
  n_total: number;
  n_done: number;
  revision: string | null;
  config: Partial<RuntimeConfig> | null;
  metrics: EvalMetrics | null;
  error: string | null;
}

export interface EvalItem extends Item {
  gold: number;
  flip: boolean;
  error: "" | "false_remove" | "missed";
}

export interface LLMRun {
  model: string;
  dataset: string;
  split: string;
  condition: string;
  done: number;
  total: number | null;
  running: boolean;
  updated_seconds_ago: number;
  macro_f1?: number;
  toxic_f1?: number;
  accuracy?: number;
  toxic_seen?: number;
  toxic_recall?: number | null;
  false_positives?: number;
  flip_macro_f1?: number | null;
  p_missing?: number;
  tokens_per_comment?: number;
  latency_ms_median?: number;
}

export interface Experiments {
  llm_runs: LLMRun[];
  figures: { name: string; file: string; updated: number }[];
}
