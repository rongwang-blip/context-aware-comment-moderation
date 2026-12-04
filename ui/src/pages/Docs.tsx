import clsx from "clsx";
import { useEffect, useId, useState } from "react";
import Markdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { api } from "../api";
import { Panel } from "../components/ui";

interface DocEntry {
  name: string;
  title: string;
}

/** Mermaid is large, so it loads only when a page has a diagram. Strict mode: no scripts or HTML from diagram text. */
function Mermaid({ chart }: { chart: string }) {
  const id = useId().replace(/[^a-zA-Z0-9]/g, "");
  const [svg, setSvg] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    let cancelled = false;
    void import("mermaid").then(async ({ default: mermaid }) => {
      const dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
      mermaid.initialize({ startOnLoad: false, securityLevel: "strict", theme: dark ? "dark" : "default" });
      try {
        const { svg } = await mermaid.render(`mermaid-${id}`, chart);
        if (!cancelled) setSvg(svg);
      } catch (e) {
        if (!cancelled) setError(String(e));
      }
    });
    return () => {
      cancelled = true;
    };
  }, [chart, id]);
  if (error) return <pre className="text-xs text-red-700">{error}</pre>;
  // The SVG comes from mermaid in strict mode, rendering our own docs
  return <div className="not-prose my-4 overflow-x-auto" dangerouslySetInnerHTML={{ __html: svg }} />;
}

/** Turns repo-relative links into app links (docs) or plain text (source files, which the UI can't show). */
function resolveLink(href: string, current: string): { kind: "doc"; to: string } | { kind: "external"; to: string } | { kind: "repo"; to: string } | { kind: "anchor"; to: string } {
  if (/^https?:\/\//.test(href)) return { kind: "external", to: href };
  if (href.startsWith("#")) return { kind: "anchor", to: href };
  const path = href.split("#")[0];
  const file = path.split("/").pop() ?? "";
  if (file.endsWith(".md")) {
    const stem = file.replace(/\.md$/, "").toLowerCase();
    return { kind: "doc", to: `#/docs/${stem === "readme" ? "readme" : stem}` };
  }
  return { kind: "repo", to: current === "readme" ? path : path.replace(/^\.\.\//, "") };
}

export default function DocsPage({ doc }: { doc: string }) {
  const [docs, setDocs] = useState<DocEntry[]>([]);
  const [page, setPage] = useState<{ name: string; markdown: string } | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    void api<{ items: DocEntry[] }>("/v1/docs").then((r) => setDocs(r.items), (e) => setError((e as Error).message));
  }, []);

  useEffect(() => {
    setError("");
    void api<{ name: string; markdown: string }>(`/v1/docs/${encodeURIComponent(doc)}`).then(
      (r) => {
        setPage(r);
        window.scrollTo(0, 0);
      },
      (e) => setError((e as Error).message),
    );
  }, [doc]);

  const components: Components = {
    code({ className, children, ...props }) {
      if (/language-mermaid/.test(className ?? "")) return <Mermaid chart={String(children).trim()} />;
      return <code className={className} {...props}>{children}</code>;
    },
    pre({ children, ...props }) {
      // A mermaid block renders as a diagram, not inside <pre>
      const child = Array.isArray(children) ? children[0] : children;
      if (child && typeof child === "object" && "props" in child && /language-mermaid/.test((child.props as { className?: string }).className ?? "")) {
        return <>{children}</>;
      }
      return <pre {...props}>{children}</pre>;
    },
    a({ href = "", children }) {
      const link = resolveLink(href, doc);
      if (link.kind === "external") return <a href={link.to} target="_blank" rel="noopener noreferrer">{children}</a>;
      if (link.kind === "doc") return <a href={link.to}>{children}</a>;
      if (link.kind === "anchor") return <span>{children}</span>;
      return <span title={`In the repository: ${link.to}`} className="underline decoration-dotted">{children}</span>;
    },
    img({ src = "", alt }) {
      const url = typeof src === "string" && !/^https?:\/\//.test(src) ? `/docs-assets/${src.replace(/^(\.\/|docs\/)/, "")}` : String(src);
      return <img src={url} alt={alt ?? ""} className="rounded-lg border border-slate-200 dark:border-slate-700" />;
    },
  };

  return (
    <div className="mx-auto grid max-w-6xl gap-4 md:grid-cols-[200px_1fr]">
      <nav aria-label="Documentation" className="flex flex-col gap-1 md:sticky md:top-4 md:self-start">
        {docs.map((d) => (
          <a
            key={d.name}
            href={`#/docs/${d.name}`}
            aria-current={d.name === doc ? "page" : undefined}
            className={clsx(
              "rounded-md px-3 py-1.5 text-sm",
              d.name === doc ? "bg-slate-900 font-medium text-white dark:bg-slate-100 dark:text-slate-900" : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800",
            )}
          >
            {d.title}
          </a>
        ))}
      </nav>
      <Panel className="min-w-0 p-6">
        {error ? (
          <p className="text-sm text-red-700 dark:text-red-300">{error}</p>
        ) : page ? (
          <article className="prose prose-slate max-w-none dark:prose-invert prose-table:text-sm prose-code:before:content-none prose-code:after:content-none">
            <Markdown remarkPlugins={[remarkGfm]} components={components}>{page.markdown}</Markdown>
          </article>
        ) : (
          <p className="text-sm text-slate-500">Loading…</p>
        )}
      </Panel>
    </div>
  );
}
