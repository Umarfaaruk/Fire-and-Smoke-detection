// Runs the model away from the page's main thread, so that the page stays responsive.
import type { InferenceSession, Tensor } from "onnxruntime-web";
import config from "../model.config.json";
import type { Request, Response } from "./messages";
import { decode, letterbox, toTensor } from "./yolo";

interface Model {
  session: InferenceSession;
  createTensor: (data: Float32Array, dims: number[]) => Tensor;
  backend: "webgpu" | "wasm";
}

const size = config.inputSize;
const canvas = new OffscreenCanvas(size, size);
const context = canvas.getContext("2d", { willReadFrequently: true })!;
let model: Model | undefined;

const send = (message: Response) => self.postMessage(message);
const describe = (error: unknown) => (error instanceof Error ? error.message : String(error));

self.onmessage = async ({ data }: MessageEvent<Request>) => {
  if (data.type === "load") {
    try {
      model = await loadModel(await download(`/model/${config.file}`));
      send({ type: "ready", backend: model.backend });
    } catch (error) {
      send({ type: "load-error", message: describe(error) });
    }
    return;
  }

  try {
    const started = performance.now();
    const detections = await detect(data.image, data.classes);
    send({ type: "result", id: data.id, detections, milliseconds: performance.now() - started });
  } catch (error) {
    send({ type: "detect-error", id: data.id, message: describe(error) });
  } finally {
    data.image.close();
  }
};

async function download(url: string): Promise<Uint8Array> {
  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error(`HTTP ${response.status}`);
  const total = Number(response.headers.get("content-length")) || 0;
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (const reader = response.body.getReader(); ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    send({ type: "progress", loaded, total });
  }
  const data = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    data.set(chunk, offset);
    offset += chunk.length;
  }
  return data;
}

async function loadModel(data: Uint8Array): Promise<Model> {
  const gpu = (navigator as { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  if (await gpu?.requestAdapter().catch(() => null)) {
    try {
      const ort = await import("onnxruntime-web/webgpu");
      const session = await ort.InferenceSession.create(data, { executionProviders: ["webgpu"] });
      return {
        session,
        createTensor: (values, dims) => new ort.Tensor("float32", values, dims),
        backend: "webgpu",
      };
    } catch (error) {
      console.warn("WebGPU is not usable, falling back to the CPU.", error);
    }
  }
  const ort = await import("onnxruntime-web/wasm");
  const session = await ort.InferenceSession.create(data, { executionProviders: ["wasm"] });
  return {
    session,
    createTensor: (values, dims) => new ort.Tensor("float32", values, dims),
    backend: "wasm",
  };
}

async function detect(image: ImageBitmap, classes: typeof config.classes) {
  if (!model) throw new Error("The model is not loaded.");
  const box = letterbox(image.width, image.height, size);
  context.fillStyle = "rgb(114 114 114)";
  context.fillRect(0, 0, size, size);
  context.drawImage(image, box.left, box.top, box.width, box.height);
  const pixels = context.getImageData(0, 0, size, size).data;

  const { session, createTensor } = model;
  const input = createTensor(toTensor(pixels), [1, 3, size, size]);
  const outputs = await session.run({ [session.inputNames[0]!]: input });
  const output = outputs[session.outputNames[0]!]!;
  const detections = decode(output.data as Float32Array, classes, box, image.width, image.height);
  input.dispose();
  output.dispose();
  return detections;
}
