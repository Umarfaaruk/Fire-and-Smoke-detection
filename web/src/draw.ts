import type { Detection } from "./yolo";

const COLORS: Record<string, { box: string; text: string }> = {
  fire: { box: "#ff6a2b", text: "#1c0d05" },
  smoke: { box: "#d5dde3", text: "#14191d" },
};

/** Draws labelled boxes. The canvas must have the same pixel size as the image. */
export function drawDetections(context: CanvasRenderingContext2D, detections: Detection[]): void {
  const { width, height } = context.canvas;
  const unit = Math.max(width, height) / 640;
  const fontSize = 15 * unit;
  context.font = `600 ${fontSize}px "Geist Variable", sans-serif`;
  context.textBaseline = "middle";

  for (const { label, score, x, y, width: w, height: h } of detections) {
    const color = COLORS[label] ?? COLORS.smoke!;
    // A dark outline keeps the box visible on bright images.
    context.strokeStyle = "rgb(0 0 0 / 0.55)";
    context.lineWidth = 5 * unit;
    context.strokeRect(x, y, w, h);
    context.strokeStyle = color.box;
    context.lineWidth = 2.5 * unit;
    context.strokeRect(x, y, w, h);

    const text = `${label} ${Math.round(score * 100)}%`;
    const tagWidth = context.measureText(text).width + 12 * unit;
    const tagHeight = fontSize * 1.5;
    const tagX = Math.max(0, Math.min(x, width - tagWidth));
    const tagY = y >= tagHeight ? y - tagHeight : y;
    context.fillStyle = color.box;
    context.fillRect(tagX, tagY, tagWidth, tagHeight);
    context.fillStyle = color.text;
    context.fillText(text, tagX + 6 * unit, tagY + tagHeight / 2);
  }
}
