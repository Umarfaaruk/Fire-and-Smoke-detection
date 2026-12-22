// Image preparation and output decoding for a YOLO11 detection model.

export interface ClassConfig {
  name: string;
  threshold: number;
}

export interface Detection {
  label: string;
  score: number;
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Letterbox {
  scale: number;
  left: number;
  top: number;
  width: number;
  height: number;
}

const IOU_LIMIT = 0.45;

/** Fits an image into a square and centers it, keeping its proportions. */
export function letterbox(width: number, height: number, size: number): Letterbox {
  const scale = Math.min(size / width, size / height);
  const w = Math.round(width * scale);
  const h = Math.round(height * scale);
  return {
    scale,
    left: Math.floor((size - w) / 2),
    top: Math.floor((size - h) / 2),
    width: w,
    height: h,
  };
}

/** Converts RGBA pixels to a planar RGB tensor with values from 0 to 1. */
export function toTensor(rgba: Uint8ClampedArray): Float32Array {
  const pixels = rgba.length / 4;
  const tensor = new Float32Array(pixels * 3);
  for (let i = 0; i < pixels; i++) {
    tensor[i] = rgba[i * 4]! / 255;
    tensor[i + pixels] = rgba[i * 4 + 1]! / 255;
    tensor[i + pixels * 2] = rgba[i * 4 + 2]! / 255;
  }
  return tensor;
}

/**
 * Reads the raw output, laid out as [cx, cy, w, h, score of each class] x anchors, and
 * returns the boxes in pixels of the original image, best first.
 */
export function decode(
  output: Float32Array,
  classes: ClassConfig[],
  box: Letterbox,
  imageWidth: number,
  imageHeight: number,
): Detection[] {
  const anchors = output.length / (4 + classes.length);
  const found: Detection[] = [];

  for (let i = 0; i < anchors; i++) {
    let best = 0;
    for (let c = 1; c < classes.length; c++) {
      if (output[(4 + c) * anchors + i]! > output[(4 + best) * anchors + i]!) best = c;
    }
    const score = output[(4 + best) * anchors + i]!;
    const { name, threshold } = classes[best]!;
    if (score < threshold) continue;

    const cx = output[i]!;
    const cy = output[anchors + i]!;
    const w = output[2 * anchors + i]!;
    const h = output[3 * anchors + i]!;
    const x1 = clamp((cx - w / 2 - box.left) / box.scale, imageWidth);
    const y1 = clamp((cy - h / 2 - box.top) / box.scale, imageHeight);
    const x2 = clamp((cx + w / 2 - box.left) / box.scale, imageWidth);
    const y2 = clamp((cy + h / 2 - box.top) / box.scale, imageHeight);
    found.push({ label: name, score, x: x1, y: y1, width: x2 - x1, height: y2 - y1 });
  }
  return suppressOverlaps(found);
}

/** Keeps the best box where several boxes of the same class cover the same thing. */
function suppressOverlaps(detections: Detection[]): Detection[] {
  const kept: Detection[] = [];
  for (const candidate of detections.sort((a, b) => b.score - a.score)) {
    if (!kept.some((k) => k.label === candidate.label && iou(k, candidate) > IOU_LIMIT)) {
      kept.push(candidate);
    }
  }
  return kept;
}

function iou(a: Detection, b: Detection): number {
  const w = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x);
  const h = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y);
  if (w <= 0 || h <= 0) return 0;
  return (w * h) / (a.width * a.height + b.width * b.height - w * h);
}

function clamp(value: number, max: number): number {
  return Math.min(Math.max(value, 0), max);
}
