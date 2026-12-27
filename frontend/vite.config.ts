/// <reference types="vitest/config" />
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// port 5173 is the one the FastAPI CORS settings allow
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { port: 5173 },
  // plotly.js is ~1.2 MB on its own, but it's a lazy chunk (only loads when a chart shows up),
  // so raise the warning limit instead of getting yelled at on every build
  build: { chunkSizeWarningLimit: 1300 },
  test: { environment: "node" },
});
