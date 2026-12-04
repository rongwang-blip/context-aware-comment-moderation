import clsx from "clsx";
import { BookOpen, ListChecks, Settings2 } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api, apiKey } from "./api";
import { Button, Chip, inputClass } from "./components/ui";
import ConfigPage from "./pages/Config";
import DocsPage from "./pages/Docs";
import ModerationPage from "./pages/Moderation";
import type { Info } from "./types";

type Page = { name: "moderation" } | { name: "config" } | { name: "docs"; doc: string };

/** Hash routes, so the service serves one static page: #/moderation, #/config, #/docs/<name> */
function parseHash(): Page {
  const [, page, doc] = window.location.hash.split("/");
  if (page === "config") return { name: "config" };
  if (page === "docs") return { name: "docs", doc: doc || "usage" };
  return { name: "moderation" };
}

const nav = [
  { name: "moderation", label: "Moderation", href: "#/moderation", icon: ListChecks },
  { name: "config", label: "Configuration", href: "#/config", icon: Settings2 },
  { name: "docs", label: "Docs", href: "#/docs/usage", icon: BookOpen },
] as const;

export default function App() {
  const [page, setPage] = useState<Page>(parseHash);
  const [info, setInfo] = useState<Info | null>(null);
  const [status, setStatus] = useState<{ ok: boolean; text: string }>({ ok: false, text: "Connecting…" });
  const [keyInput, setKeyInput] = useState(apiKey.get());

  useEffect(() => {
    const onHash = () => setPage(parseHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const connect = useCallback(async () => {
    try {
      setInfo(await api<Info>("/v1/info"));
      setStatus({ ok: true, text: "Connected" });
    } catch (e) {
      setInfo(null);
      setStatus({ ok: false, text: (e as Error).message });
    }
  }, []);

  useEffect(() => void connect(), [connect]);

  return (
    <div className="min-h-screen">
      <header className="flex flex-wrap items-center gap-3 border-b border-slate-200 bg-white px-5 py-3 dark:border-slate-800 dark:bg-slate-900">
        <h1 className="mr-2 text-base font-semibold">Moderation cascade</h1>
        <nav className="flex gap-1" aria-label="Pages">
          {nav.map(({ name, label, href, icon: Icon }) => (
            <a
              key={name}
              href={href}
              aria-current={page.name === name ? "page" : undefined}
              className={clsx(
                "inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium",
                page.name === name ? "bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900" : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800",
              )}
            >
              <Icon size={15} aria-hidden /> {label}
            </a>
          ))}
        </nav>
        <Chip>
          <span className={clsx("h-2 w-2 rounded-full", status.ok ? "bg-emerald-500" : "bg-red-500")} />
          {status.text}
        </Chip>
        {info && (
          <Chip>{info.llm_enabled ? "LLM tier on" : "LLM tier off: escalations go to review"}</Chip>
        )}
        <span className="flex-1" />
        <form
          className="flex items-center gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            apiKey.set(keyInput);
            void connect();
          }}
        >
          <label className="sr-only" htmlFor="key">API key</label>
          <input id="key" type="password" autoComplete="off" placeholder="API key (if required)" value={keyInput} onChange={(e) => setKeyInput(e.target.value)} className={clsx(inputClass, "w-52")} />
          <Button type="submit" variant="primary">Connect</Button>
        </form>
      </header>

      <main className="p-5">
        {page.name === "moderation" && <ModerationPage info={info} onStatus={setStatus} />}
        {page.name === "config" && <ConfigPage connected={status.ok} onApplied={connect} />}
        {page.name === "docs" && <DocsPage doc={page.doc} />}
      </main>
    </div>
  );
}
