import type { ClassConfig, Detection } from "./yolo";

export type Request =
  | { type: "load" }
  | { type: "detect"; id: number; image: ImageBitmap; classes: ClassConfig[] };

export type Response =
  | { type: "progress"; loaded: number; total: number }
  | { type: "ready"; backend: "webgpu" | "wasm" }
  | { type: "load-error"; message: string }
  | { type: "result"; id: number; detections: Detection[]; milliseconds: number }
  | { type: "detect-error"; id: number; message: string };
