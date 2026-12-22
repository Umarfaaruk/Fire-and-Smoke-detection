import type { Request, Response } from "./messages";
import type { ClassConfig, Detection } from "./yolo";

export interface Result {
  detections: Detection[];
  milliseconds: number;
}

/** Talks to the worker that runs the model. */
export class Detector {
  private worker?: Worker;
  private loading?: Promise<void>;
  private nextId = 0;
  private readonly pending = new Map<
    number,
    { resolve: (result: Result) => void; reject: (error: Error) => void }
  >();

  constructor(private readonly onProgress: (loaded: number, total: number) => void) {}

  /** Downloads and starts the model once. After a failure it can be called again. */
  load(): Promise<void> {
    this.loading ??= this.start().catch((error: unknown) => {
      this.worker?.terminate();
      this.loading = undefined;
      throw error;
    });
    return this.loading;
  }

  async detect(image: ImageBitmap, classes: ClassConfig[]): Promise<Result> {
    await this.load();
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.post({ type: "detect", id, image, classes }, [image]);
    });
  }

  private start(): Promise<void> {
    return new Promise((resolve, reject) => {
      this.worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
      this.worker.onerror = (event) => reject(new Error(event.message || "The worker failed."));
      this.worker.onmessage = ({ data }: MessageEvent<Response>) => {
        switch (data.type) {
          case "progress":
            this.onProgress(data.loaded, data.total);
            break;
          case "ready":
            resolve();
            break;
          case "load-error":
            reject(new Error(data.message));
            break;
          case "result":
            this.pending.get(data.id)?.resolve(data);
            this.pending.delete(data.id);
            break;
          case "detect-error":
            this.pending.get(data.id)?.reject(new Error(data.message));
            this.pending.delete(data.id);
            break;
        }
      };
      this.post({ type: "load" });
    });
  }

  private post(message: Request, transfer: Transferable[] = []): void {
    this.worker!.postMessage(message, transfer);
  }
}
