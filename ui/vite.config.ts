import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The build goes into the Python package, so the service serves it at /ui/ without Node installed.
// `npm run dev` serves on :5173 and forwards API calls to a service on :8000 (`modcascade serve`).
export default defineConfig({
  base: "/ui/",
  plugins: [react(), tailwindcss()],
  build: { outDir: "../src/modcascade/service/static", emptyOutDir: true, chunkSizeWarningLimit: 2000 },
  server: {
    proxy: { "/v1": "http://localhost:8000", "/docs-assets": "http://localhost:8000" },
  },
});
