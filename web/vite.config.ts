import { defineConfig } from "vite";

// Cross-origin isolation lets the WebAssembly runtime use several CPU threads.
// vercel.json sends the same headers in production.
const headers = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  worker: { format: "es" },
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  server: { headers },
  preview: { headers },
});
