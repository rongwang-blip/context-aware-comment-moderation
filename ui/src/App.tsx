import { BookOpen, Bot, ChartLine, FlaskConical, KeyRound, ListChecks, Monitor, Moon, Settings2, ShieldCheck, Sun } from "lucide-react";
import { lazy, Suspense, useCallback, useEffect, useState } from "react";
import { toast } from "sonner";
import { api, apiKey } from "@/api";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Toaster } from "@/components/ui/sonner";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { ThemeProvider, useTheme, type Theme } from "@/lib/theme";
import { cn } from "@/lib/utils";
import ConfigPage from "@/pages/Config";
import EvaluationPage from "@/pages/Evaluation";
import ExperimentsPage from "@/pages/Experiments";
import ModerationPage from "@/pages/Moderation";
import type { Info } from "@/types";

// The docs page brings the markdown renderer: load it only when it's opened
const DocsPage = lazy(() => import("@/pages/Docs"));

type Page = { name: "moderation" } | { name: "evaluation" } | { name: "experiments" } | { name: "config" } | { name: "docs"; doc: string };

/** Hash routes, so the service serves one static page: #/moderation, #/evaluation, #/config, #/docs/<name> */
function parseHash(): Page {
  const [, page, doc] = window.location.hash.split("/");
  if (page === "config") return { name: "config" };
  if (page === "evaluation") return { name: "evaluation" };
  if (page === "experiments") return { name: "experiments" };
  if (page === "docs") return { name: "docs", doc: doc || "usage" };
  return { name: "moderation" };
}

const nav = [
  { name: "moderation", label: "Moderation", href: "#/moderation", icon: ListChecks },
  { name: "evaluation", label: "Evaluation", href: "#/evaluation", icon: FlaskConical },
  { name: "experiments", label: "Experiments", href: "#/experiments", icon: ChartLine },
  { name: "config", label: "Configuration", href: "#/config", icon: Settings2 },
  { name: "docs", label: "Docs", href: "#/docs/usage", icon: BookOpen },
] as const;

export type Status = { ok: boolean; text: string };

export default function App() {
  return (
    <ThemeProvider>
      <TooltipProvider delayDuration={200}>
        <Shell />
        <Toaster position="bottom-right" richColors closeButton />
      </TooltipProvider>
    </ThemeProvider>
  );
}

function Shell() {
  const [page, setPage] = useState<Page>(parseHash);
  const [info, setInfo] = useState<Info | null>(null);
  const [status, setStatus] = useState<Status>({ ok: false, text: "Connecting…" });

  useEffect(() => {
    const onHash = () => setPage(parseHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const connect = useCallback(async () => {
    try {
      setInfo(await api<Info>("/v1/info"));
      setStatus({ ok: true, text: "Connected" });
      return true;
    } catch (e) {
      setInfo(null);
      setStatus({ ok: false, text: (e as Error).message });
      return false;
    }
  }, []);

  useEffect(() => void connect(), [connect]);

  return (
    <div className="min-h-screen bg-muted/40">
      <header className="sticky top-0 z-30 border-b bg-background/90 backdrop-blur supports-[backdrop-filter]:bg-background/70">
        <div className="mx-auto flex h-14 max-w-[1600px] items-center gap-4 px-5">
          <a href="#/moderation" className="flex items-center gap-2 font-semibold">
            <span className="grid size-7 place-items-center rounded-md bg-primary text-primary-foreground">
              <ShieldCheck className="size-4" aria-hidden />
            </span>
            <span className="hidden sm:inline">Moderation cascade</span>
          </a>
          <nav className="flex items-center gap-1" aria-label="Pages">
            {nav.map(({ name, label, href, icon: Icon }) => (
              <Button key={name} asChild variant={page.name === name ? "secondary" : "ghost"} size="sm">
                <a href={href} aria-current={page.name === name ? "page" : undefined}>
                  <Icon aria-hidden /> <span className="hidden md:inline">{label}</span>
                </a>
              </Button>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-2">
            {info && <ModelBadge info={info} />}
            <StatusBadge status={status} info={info} />
            <ApiKeyButton onSave={async () => {
              if (await connect()) toast.success("Connected");
            }} />
            <ThemeButton />
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1600px] p-5">
        {page.name === "moderation" && <ModerationPage info={info} onStatus={setStatus} />}
        {page.name === "evaluation" && <EvaluationPage info={info} />}
        {page.name === "experiments" && <ExperimentsPage info={info} />}
        {page.name === "config" && <ConfigPage connected={status.ok} onApplied={connect} />}
        {page.name === "docs" && (
          <Suspense fallback={<p className="p-10 text-center text-sm text-muted-foreground">Loading…</p>}>
            <DocsPage doc={page.doc} />
          </Suspense>
        )}
      </main>
    </div>
  );
}

function StatusBadge({ status, info }: { status: Status; info: Info | null }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Badge variant="outline" className="h-7 gap-1.5 px-2.5" tabIndex={0}>
          <span className={cn("size-2 rounded-full", status.ok ? "bg-allow" : "bg-remove")} aria-hidden />
          {status.text}
        </Badge>
      </TooltipTrigger>
      <TooltipContent className="max-w-sm">
        {info ? (
          <div className="space-y-1 text-xs">
            <p>{info.llm ? `LLM tier: ${info.llm.label} (${info.llm.model})` : "LLM tier off: escalated comments go to human review"}</p>
            <p>Routing: {info.routing.policy.replaceAll("_", " ")}{info.routing.context_weight ? ` (w = ${info.routing.context_weight})` : ""}</p>
            {Object.entries(info.versions).map(([k, v]) => <p key={k} className="font-mono opacity-80">{k}: {v}</p>)}
          </div>
        ) : (
          "Not connected to the moderation service"
        )}
      </TooltipContent>
    </Tooltip>
  );
}

/** The model the LLM tier uses right now, or that it's off. Links to where it's changed. */
function ModelBadge({ info }: { info: Info }) {
  const llm = info.llm;
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <a href="#/config" className="hidden sm:block">
          <Badge variant="outline" className={cn("h-7 gap-1.5 px-2.5", llm && "border-tier-llm/40")}>
            <Bot className={cn("size-3.5", llm ? "text-tier-llm" : "text-muted-foreground")} aria-hidden />
            {llm ? llm.label : "LLM off"}
            {llm?.external && <span className="text-muted-foreground">· API</span>}
          </Badge>
        </a>
      </TooltipTrigger>
      <TooltipContent>
        {llm ? <span className="font-mono">{llm.model}</span> : "No LLM tier: escalated comments go to human review"}
        <span className="block opacity-70">Change it on the Configuration page</span>
      </TooltipContent>
    </Tooltip>
  );
}

function ApiKeyButton({ onSave }: { onSave: () => void }) {
  const [open, setOpen] = useState(false);
  const [key, setKey] = useState(apiKey.get());
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant="ghost" size="icon-sm" aria-label="API key">
          <KeyRound />
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-80">
        <form
          className="flex flex-col gap-3"
          onSubmit={(e) => {
            e.preventDefault();
            apiKey.set(key);
            setOpen(false);
            onSave();
          }}
        >
          <div className="space-y-1">
            <Label htmlFor="api-key">API key</Label>
            <p className="text-xs text-muted-foreground">Only if the service was started with MODERATION_API_KEY. Kept for this browser tab.</p>
          </div>
          <Input id="api-key" type="password" autoComplete="off" value={key} onChange={(e) => setKey(e.target.value)} />
          <Button type="submit" size="sm">Connect</Button>
        </form>
      </PopoverContent>
    </Popover>
  );
}

const themes: { value: Theme; icon: typeof Sun; label: string }[] = [
  { value: "light", icon: Sun, label: "Light" },
  { value: "dark", icon: Moon, label: "Dark" },
  { value: "system", icon: Monitor, label: "System" },
];

function ThemeButton() {
  const { theme, setTheme } = useTheme();
  const current = themes.find((t) => t.value === theme) ?? themes[2];
  const next = themes[(themes.indexOf(current) + 1) % themes.length];
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button variant="ghost" size="icon-sm" aria-label={`Theme: ${current.label}. Switch to ${next.label}`} onClick={() => setTheme(next.value)}>
          <current.icon />
        </Button>
      </TooltipTrigger>
      <TooltipContent>Theme: {current.label}</TooltipContent>
    </Tooltip>
  );
}
