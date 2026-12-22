// Puts the ONNX model named in model.config.json into public/model, unless it is already there.
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";

const root = new URL("..", import.meta.url);
const config = JSON.parse(await readFile(new URL("model.config.json", root), "utf8"));
const target = new URL(`public/model/${config.file}`, root);
const sha256 = (data) => createHash("sha256").update(data).digest("hex");

const existing = await readFile(target).catch(() => null);
if (existing && sha256(existing) === config.sha256) {
  console.log(`Model is ready: ${config.file}`);
} else if (!config.url) {
  throw new Error(`public/model/${config.file} is missing or does not match model.config.json.`);
} else {
  console.log(`Downloading ${config.url}`);
  const response = await fetch(config.url);
  if (!response.ok) throw new Error(`Model download failed: HTTP ${response.status}`);
  const data = Buffer.from(await response.arrayBuffer());
  if (sha256(data) !== config.sha256) throw new Error("The downloaded model has the wrong checksum.");
  await mkdir(new URL(".", target), { recursive: true });
  await writeFile(target, data);
  console.log(`Saved ${config.file} (${(data.length / 1e6).toFixed(1)} MB)`);
}
