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
  demo: { enabled: boolean; running: boolean };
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
}

export interface ConfigView {
  effective: RuntimeConfig;
  file: RuntimeConfig;
  source: "file" | "override";
  updated_at: string | null;
  revision: string;
  config_path: string | null;
  has_context_model: boolean;
  restart_only: Record<string, unknown>;
  restart_needed?: string[];
}

export interface ConfigChange {
  at: string;
  action: string;
  revision: string;
  runtime: RuntimeConfig;
}
