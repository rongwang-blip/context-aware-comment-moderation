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
  resolve: { alias: { "@": path.resolve(__dirname, "src") } },
  build: { outDir: "../src/modcascade/service/static", emptyOutDir: true, chunkSizeWarningLimit: 2000 },
  server: {
    proxy: { "/v1": api, "/docs-assets": api },
  },
});
