import { useEffect, useId, useState } from "react";
import Markdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { api } from "@/api";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useTheme } from "@/lib/theme";

interface DocEntry {
  name: string;
  title: string;
}

/** Mermaid is large, so it loads only when a page has a diagram. Strict mode: no scripts or HTML from diagram text. */
function Mermaid({ chart }: { chart: string }) {
  const id = useId().replace(/[^a-zA-Z0-9]/g, "");
  const { resolved } = useTheme();
  const [svg, setSvg] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    let cancelled = false;
    void import("mermaid").then(async ({ default: mermaid }) => {
      mermaid.initialize({ startOnLoad: false, securityLevel: "strict", theme: resolved === "dark" ? "dark" : "neutral" });
      try {
        const { svg } = await mermaid.render(`mermaid-${id}-${resolved}`, chart);
        if (!cancelled) setSvg(svg);
      } catch (e) {
        if (!cancelled) setError(String(e));
      }
    });
    return () => {
      cancelled = true;
    };
  }, [chart, id, resolved]);
  if (error) return <pre className="text-xs text-destructive">{error}</pre>;
  if (!svg) return <Skeleton className="not-prose my-4 h-64" />;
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
      return <img src={url} alt={alt ?? ""} className="rounded-lg border" />;
    },
  };

  return (
    <div className="mx-auto grid max-w-6xl gap-5 md:grid-cols-[210px_1fr]">
      <nav aria-label="Documentation" className="flex flex-col gap-1 md:sticky md:top-20 md:self-start">
        <p className="px-3 pb-1 text-xs font-medium tracking-wider text-muted-foreground uppercase">Documentation</p>
        {docs.map((d) => (
          <Button key={d.name} asChild variant={d.name === doc ? "secondary" : "ghost"} size="sm" className="justify-start">
            <a href={`#/docs/${d.name}`} aria-current={d.name === doc ? "page" : undefined}>{d.title}</a>
          </Button>
        ))}
      </nav>
      <Card className="min-w-0">
        <CardContent className="px-8 py-4">
          {error ? (
            <p className="text-sm text-destructive">{error}</p>
          ) : page ? (
            <article className="prose prose-neutral max-w-none dark:prose-invert prose-headings:scroll-mt-20 prose-table:text-sm prose-code:rounded prose-code:bg-muted prose-code:px-1 prose-code:py-0.5 prose-code:font-normal prose-code:before:content-none prose-code:after:content-none prose-pre:bg-muted prose-pre:text-foreground">
              <Markdown remarkPlugins={[remarkGfm]} components={components}>{page.markdown}</Markdown>
            </article>
          ) : (
            <div className="space-y-3"><Skeleton className="h-8 w-1/3" /><Skeleton className="h-4" /><Skeleton className="h-4 w-5/6" /></div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
