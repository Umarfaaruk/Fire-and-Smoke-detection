/**
 * Turns per-frame detections into events, like EventTracker in fire_smoke/detection.py.
 * An event starts after `confirm` detected frames in a row and ends after `release` clear ones.
 */
export class EventTracker {
  active = false;
  private hits = 0;
  private misses = 0;

  constructor(
    private readonly confirm = 3,
    private readonly release = 15,
  ) {}

  /** Records one frame. Returns true if an event starts on this frame. */
  update(detected: boolean): boolean {
    if (detected) {
      this.hits++;
      this.misses = 0;
      if (!this.active && this.hits >= this.confirm) {
        this.active = true;
        return true;
      }
    } else {
      this.hits = 0;
      this.misses++;
      if (this.misses >= this.release) this.active = false;
    }
    return false;
  }
}
