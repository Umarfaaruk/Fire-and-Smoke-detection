import "@fontsource-variable/geist/wght.css";
import cameraIcon from "@phosphor-icons/core/assets/regular/video-camera.svg?raw";
import githubIcon from "@phosphor-icons/core/assets/regular/github-logo.svg?raw";
import soundOffIcon from "@phosphor-icons/core/assets/regular/bell-slash.svg?raw";
import soundOnIcon from "@phosphor-icons/core/assets/regular/bell-ringing.svg?raw";
import stopIcon from "@phosphor-icons/core/assets/regular/stop.svg?raw";
import uploadIcon from "@phosphor-icons/core/assets/regular/upload-simple.svg?raw";
import config from "../model.config.json";
import { Detector } from "./detector";
import { drawDetections } from "./draw";
import { EventTracker } from "./events";
import "./style.css";
import type { ClassConfig, Detection } from "./yolo";

const MAX_EVENTS = 12;
const SENSITIVITY_SHIFT = { low: 0.15, normal: 0, high: -0.15 };

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const stage = $("stage");
const photo = $<HTMLImageElement>("photo");
const video = $<HTMLVideoElement>("video");
const overlay = $<HTMLCanvasElement>("overlay");
const overlayContext = overlay.getContext("2d")!;
const fileInput = $<HTMLInputElement>("file");
const cameraButton = $<HTMLButtonElement>("camera");
const soundButton = $<HTMLButtonElement>("sound");
const status = $("status");
const statusTitle = $("status-title");
const statusDetail = $("status-detail");
const findings = $("findings");
const progress = $<HTMLProgressElement>("progress");
const eventsSection = $("events");
const eventList = $("event-list");
const samples = document.querySelectorAll<HTMLButtonElement>("[data-sample]");

const icons: Record<string, string> = {
  upload: uploadIcon,
  camera: cameraIcon,
  github: githubIcon,
  sound: soundOffIcon,
};
for (const [name, svg] of Object.entries(icons)) {
  for (const slot of document.querySelectorAll(`[data-icon="${name}"]`)) slot.innerHTML = svg;
}

const detector = new Detector((loaded, total) => {
  progress.hidden = false;
  if (total) progress.value = loaded / total;
  statusDetail.textContent = `${(loaded / 1e6).toFixed(0)} of ${
    total ? (total / 1e6).toFixed(0) : "38"
  } MB. This happens once.`;
});

// Every new source gets a new number. Work that belongs to an older source is dropped.
let session = 0;
let stream: MediaStream | undefined;
let objectUrl: string | undefined;
let soundOn = false;
let audio: AudioContext | undefined;

type State = "idle" | "busy" | "clear" | "alert" | "error";

function setStatus(state: State, title: string, detail = ""): void {
  status.dataset.state = state;
  if (statusTitle.textContent !== title) statusTitle.textContent = title;
  statusDetail.textContent = detail;
  progress.hidden = true;
}

function startSession(): number {
  stream?.getTracks().forEach((track) => track.stop());
  stream = undefined;
  video.pause();
  video.removeAttribute("src");
  video.srcObject = null;
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = undefined;
  photo.removeAttribute("src");
  photo.hidden = video.hidden = true;
  overlayContext.clearRect(0, 0, overlay.width, overlay.height);
  findings.replaceChildren();
  eventList.replaceChildren();
  eventsSection.hidden = true;
  samples.forEach((button) => button.removeAttribute("aria-pressed"));
  setCameraButton(false);
  return ++session;
}

function setCameraButton(running: boolean): void {
  cameraButton.dataset.running = String(running);
  cameraButton.querySelector("[data-icon]")!.innerHTML = running ? stopIcon : cameraIcon;
  cameraButton.querySelector("[data-label]")!.textContent = running ? "Stop camera" : "Use camera";
}

function classesForSensitivity(): ClassConfig[] {
  const checked = document.querySelector<HTMLInputElement>('input[name="sensitivity"]:checked')!;
  const shift = SENSITIVITY_SHIFT[checked.value as keyof typeof SENSITIVITY_SHIFT];
  return config.classes.map(({ name, threshold }) => ({ name, threshold: threshold + shift }));
}

/** Loads the model if needed. Returns false if that failed or the source changed meanwhile. */
async function prepareModel(current: number): Promise<boolean> {
  setStatus("busy", "Getting the model ready");
  try {
    await detector.load();
  } catch (error) {
    console.error(error);
    if (current === session) {
      setStatus("error", "The model did not load", "Check your connection and try again.");
    }
    return false;
  }
  return current === session;
}

function summarize(detections: Detection[]): string {
  const labels = new Set(detections.map((d) => d.label));
  const words = ["fire", "smoke"].filter((name) => labels.has(name)).join(" and ");
  return `${words.charAt(0).toUpperCase()}${words.slice(1)} detected`;
}

function showDetections(detections: Detection[], width: number, height: number): void {
  if (overlay.width !== width || overlay.height !== height) {
    overlay.width = width;
    overlay.height = height;
  }
  overlayContext.clearRect(0, 0, width, height);
  drawDetections(overlayContext, detections);
  findings.replaceChildren(
    ...detections.slice(0, 6).map(({ label, score }) => {
      const item = document.createElement("li");
      item.dataset.label = label;
      const name = document.createElement("span");
      name.textContent = label;
      const value = document.createElement("strong");
      value.textContent = `${Math.round(score * 100)}%`;
      item.append(name, value);
      return item;
    }),
  );
}

async function checkPhoto(url: string): Promise<void> {
  const current = session;
  photo.src = url;
  photo.hidden = false;
  stage.dataset.filled = "true";
  try {
    await photo.decode();
  } catch {
    if (current === session) {
      photo.hidden = true;
      stage.dataset.filled = "false";
      setStatus("error", "This photo cannot be opened", "Try a JPG, PNG or WebP file.");
    }
    return;
  }
  if (current === session && (await prepareModel(current))) await runOnPhoto(current);
}

async function runOnPhoto(current: number): Promise<void> {
  setStatus("busy", "Checking the photo");
  try {
    const image = await createImageBitmap(photo);
    const { width, height } = image;
    const { detections, milliseconds } = await detector.detect(image, classesForSensitivity());
    if (current !== session) return;
    showDetections(detections, width, height);
    const detail = `Checked in ${(milliseconds / 1000).toFixed(2)} s on this device.`;
    if (detections.length) setStatus("alert", summarize(detections), detail);
    else setStatus("clear", "No fire or smoke found", detail);
  } catch (error) {
    console.error(error);
    if (current === session) setStatus("error", "The check failed", "Try another photo.");
  }
}

async function checkVideo(isCamera: boolean): Promise<void> {
  const current = session;
  video.hidden = false;
  stage.dataset.filled = "true";
  video.controls = !isCamera;
  eventsSection.hidden = false;
  if (!(await prepareModel(current))) return;
  try {
    await video.play();
  } catch (error) {
    if (current !== session) return;
    // Browsers can refuse to start a video by itself. The controls still work then.
    if (!(error instanceof DOMException && error.name === "NotAllowedError")) {
      setStatus("error", "This video cannot be played", "Try an MP4 or WebM file.");
      return;
    }
  }
  setStatus("busy", isCamera ? "Starting the camera" : "Checking the video");

  const tracker = new EventTracker();
  let lastTime = -1;
  while (current === session) {
    await new Promise(requestAnimationFrame);
    const isNewFrame = video.currentTime !== lastTime;
    if (current !== session) return;
    if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !isNewFrame) continue;
    lastTime = video.currentTime;

    let frame: HTMLCanvasElement;
    let detections: Detection[];
    let milliseconds: number;
    try {
      frame = captureFrame();
      const image = await createImageBitmap(frame);
      ({ detections, milliseconds } = await detector.detect(image, classesForSensitivity()));
    } catch (error) {
      console.error(error);
      if (current === session) setStatus("error", "The check failed", "Try another video.");
      return;
    }
    if (current !== session) return;

    showDetections(detections, frame.width, frame.height);
    if (tracker.update(detections.length > 0)) addEvent(frame, detections, isCamera, lastTime);
    const rate = 1000 / milliseconds;
    const detail = `${rate.toFixed(rate < 10 ? 1 : 0)} checks per second on this device.`;
    if (tracker.active) {
      setStatus("alert", detections.length ? summarize(detections) : "Alert is still on", detail);
    } else {
      setStatus("clear", detections.length ? "Confirming a detection" : "No fire or smoke", detail);
    }
  }
}

function captureFrame(): HTMLCanvasElement {
  const scale = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  canvas.getContext("2d")!.drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas;
}

function addEvent(
  frame: HTMLCanvasElement,
  detections: Detection[],
  isCamera: boolean,
  time: number,
): void {
  drawDetections(frame.getContext("2d")!, detections);
  const item = document.createElement("li");
  const image = document.createElement("img");
  image.src = frame.toDataURL("image/jpeg", 0.8);
  image.alt = `Snapshot: ${summarize(detections)}`;
  const title = document.createElement("strong");
  title.textContent = summarize(detections);
  const when = document.createElement("span");
  when.textContent = isCamera ? new Date().toLocaleTimeString() : `at ${formatTime(time)}`;
  item.append(image, title, when);
  eventList.prepend(item);
  while (eventList.children.length > MAX_EVENTS) eventList.lastElementChild!.remove();
  if (soundOn) beep();
}

function formatTime(seconds: number): string {
  return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
}

function beep(): void {
  if (!audio) return;
  const gain = audio.createGain();
  gain.gain.setValueAtTime(0.15, audio.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + 0.6);
  const tone = audio.createOscillator();
  tone.frequency.value = 880;
  tone.connect(gain).connect(audio.destination);
  tone.start();
  tone.stop(audio.currentTime + 0.6);
}

function openFile(file: File | undefined): void {
  if (!file) return;
  startSession();
  const isVideo = file.type.startsWith("video/");
  if (!isVideo && !file.type.startsWith("image/")) {
    stage.dataset.filled = "false";
    setStatus("error", "This file is not a photo or video", "Try a JPG, PNG, WebP or MP4 file.");
    return;
  }
  objectUrl = URL.createObjectURL(file);
  if (isVideo) {
    video.src = objectUrl;
    void checkVideo(false);
  } else {
    void checkPhoto(objectUrl);
  }
}

async function openCamera(): Promise<void> {
  const current = startSession();
  stage.dataset.filled = "false";
  setStatus("busy", "Waiting for the camera", "Allow camera access in your browser.");
  try {
    const opened = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 } },
    });
    if (current !== session) {
      opened.getTracks().forEach((track) => track.stop());
      return;
    }
    stream = opened;
  } catch (error) {
    if (current !== session) return;
    const denied = error instanceof DOMException && error.name === "NotAllowedError";
    setStatus(
      "error",
      denied ? "Camera access is blocked" : "No camera is available",
      denied ? "Allow the camera for this site in your browser settings." : "Try a photo or video.",
    );
    return;
  }
  video.srcObject = stream;
  setCameraButton(true);
  await checkVideo(true);
}

fileInput.addEventListener("change", () => {
  openFile(fileInput.files?.[0]);
  fileInput.value = "";
});

cameraButton.addEventListener("click", () => {
  if (cameraButton.dataset.running === "true") {
    startSession();
    stage.dataset.filled = "false";
    setStatus("idle", "Camera stopped", "Choose a photo, a video or the camera.");
  } else {
    void openCamera();
  }
});

samples.forEach((button) =>
  button.addEventListener("click", () => {
    startSession();
    button.setAttribute("aria-pressed", "true");
    void checkPhoto(`/samples/${button.dataset.sample}.jpg`);
  }),
);

soundButton.addEventListener("click", () => {
  soundOn = !soundOn;
  // Browsers only allow sound that starts from a click.
  if (soundOn) {
    audio ??= new AudioContext();
    void audio.resume();
  }
  soundButton.setAttribute("aria-pressed", String(soundOn));
  soundButton.querySelector("[data-icon]")!.innerHTML = soundOn ? soundOnIcon : soundOffIcon;
  soundButton.querySelector("[data-label]")!.textContent = soundOn ? "Sound on" : "Sound off";
});

document.querySelectorAll('input[name="sensitivity"]').forEach((input) =>
  input.addEventListener("change", () => {
    const isChecked = status.dataset.state === "clear" || status.dataset.state === "alert";
    if (!photo.hidden && isChecked) void runOnPhoto(session);
  }),
);

stage.addEventListener("dragover", (event) => {
  event.preventDefault();
  stage.dataset.dragging = "true";
});
stage.addEventListener("dragleave", () => delete stage.dataset.dragging);
stage.addEventListener("drop", (event) => {
  event.preventDefault();
  delete stage.dataset.dragging;
  openFile(event.dataTransfer?.files[0]);
});
