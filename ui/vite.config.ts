import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import path from "node:path";
import { defineConfig } from "vite";

// The build goes into the Python package, so the service serves it at /ui/ without Node installed.
// `npm run dev` serves on :5173 and forwards API calls to the service (`modcascade serve`, :8000 unless
// MODCASCADE_API says otherwise; `modcascade dev` sets it).
const api = process.env.MODCASCADE_API ?? "http://localhost:8000";

export default defineConfig({
  base: "/ui/",
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": path.resolve(import.meta.dirname, "src") } },
  build: {
    outDir: "../src/modcascade/service/static",
    emptyOutDir: true,
    chunkSizeWarningLimit: 2000,
    // Stable file names (no content hashes): the build is committed, and with hashed names every change renamed and
    // rewrote every chunk (~6 MB per commit). Now unchanged files stay byte-identical. Browsers don't serve stale
    // files because the service sends these with Cache-Control: no-cache (they revalidate by ETag).
    rolldownOptions: {
      output: {
        entryFileNames: "assets/[name].js",
        chunkFileNames: "assets/[name].js",
        assetFileNames: "assets/[name][extname]",
      },
    },
  },
  server: {
    proxy: { "/v1": api, "/docs-assets": api },
  },
});
