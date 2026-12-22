import { expect, test } from "vitest";
import { EventTracker } from "../src/events";
import { decode, letterbox, toTensor } from "../src/yolo";

const classes = [
  { name: "smoke", threshold: 0.5 },
  { name: "fire", threshold: 0.4 },
];

/** Builds the model's [values][anchors] layout from one row per anchor. */
function output(rows: number[][]): Float32Array {
  return Float32Array.from(rows[0]!.flatMap((_, value) => rows.map((row) => row[value]!)));
}

test("letterbox centers a wide image", () => {
  expect(letterbox(1280, 720, 640)).toEqual({
    scale: 0.5,
    left: 0,
    top: 140,
    width: 640,
    height: 360,
  });
});

test("toTensor separates the color channels", () => {
  const tensor = toTensor(new Uint8ClampedArray([255, 0, 51, 255, 0, 255, 102, 255]));
  expect([...tensor].map((v) => Math.round(v * 10) / 10)).toEqual([1, 0, 0, 1, 0.2, 0.4]);
});

test("decode maps boxes back to the image and applies each class threshold", () => {
  const box = letterbox(1280, 720, 640);
  const result = decode(
    output([
      [100, 240, 40, 20, 0.1, 0.45],
      [300, 240, 40, 20, 0.45, 0.1],
    ]),
    classes,
    box,
    1280,
    720,
  );
  expect(result).toHaveLength(1);
  expect(result[0]).toMatchObject({ label: "fire", x: 160, y: 180, width: 80, height: 40 });
});

test("decode keeps one of two overlapping boxes, but only within a class", () => {
  const box = letterbox(640, 640, 640);
  const result = decode(
    output([
      [100, 100, 50, 50, 0, 0.6],
      [102, 100, 50, 50, 0, 0.9],
      [100, 100, 50, 50, 0.8, 0],
    ]),
    classes,
    box,
    640,
    640,
  );
  expect(result.map((d) => [d.label, Math.round(d.score * 10)])).toEqual([
    ["fire", 9],
    ["smoke", 8],
  ]);
});

test("decode clips boxes to the image", () => {
  const box = letterbox(640, 640, 640);
  const [detection] = decode(output([[5, 5, 40, 40, 0, 0.9]]), classes, box, 640, 640);
  expect(detection).toMatchObject({ x: 0, y: 0, width: 25, height: 25 });
});

test("an event needs confirmation and survives flicker", () => {
  const tracker = new EventTracker(2, 2);
  const frames = [1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1];
  const started = frames.flatMap((hit, i) => (tracker.update(hit === 1) ? [i] : []));
  expect(started).toEqual([3, 10]);
});
