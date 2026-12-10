/* The evidence thread: a line drawn from a citation in the answer to the sentence it rests on
   in the passage beside it, like a note on a reviewer's desk. Only on wide screens, where the
   passages sit next to the answer. */
import { reducedMotion } from './util.js';

const svg = () => document.getElementById('thread');
let frame = 0;
let current = null;

function geometry(from, to) {
  const a = from.getBoundingClientRect();
  const lines = to.getClientRects();
  const b = lines.length ? lines[0] : to.getBoundingClientRect();
  if (!a.width || !b.width) return null;
  const x1 = a.right + 3;
  const y1 = a.top + a.height / 2;
  const x2 = b.left - 6;
  const y2 = b.top + b.height / 2;
  if (x2 - x1 < 24) return null; // the passage isn't beside the answer
  const bend = Math.max(40, (x2 - x1) * 0.45);
  return { x1, y1, x2, y2, d: `M${x1},${y1} C${x1 + bend},${y1} ${x2 - bend},${y2} ${x2},${y2}`, mark: b };
}

function visible(rect, clip) {
  return rect.mark.top >= clip.top - 2 && rect.mark.bottom <= clip.bottom + 2;
}

function draw(animate) {
  const s = svg();
  if (!current) return;
  const g = geometry(current.from, current.to);
  const clip = current.clip.getBoundingClientRect();
  if (!g || !visible(g, clip) || g.y1 < 0 || g.y1 > window.innerHeight) { s.innerHTML = ''; return; }
  s.setAttribute('viewBox', `0 0 ${window.innerWidth} ${window.innerHeight}`);
  s.innerHTML = `
    <path class="thread-line${animate ? ' draw' : ''}" d="${g.d}" pathLength="1"/>
    <circle class="thread-end" cx="${g.x1}" cy="${g.y1}" r="3"/>
    <circle class="thread-end" cx="${g.x2}" cy="${g.y2}" r="3"/>`;
}

/**
 * Draw a thread from `from` (a citation chip) to `to` (a sentence in a passage), scrolling the
 * passage list (`clip`, a scrolling element) so the sentence is in view first.
 */
export function showThread(from, to, clip) {
  current = { from, to, clip };
  const c = clip.getBoundingClientRect();
  const t = to.getBoundingClientRect();
  const off = t.top < c.top + 8 || t.bottom > c.bottom - 8;
  if (off) {
    const delta = t.top - c.top - c.height * 0.38;
    clip.scrollBy({ top: delta, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }
  cancelAnimationFrame(frame);
  const start = performance.now();
  const follow = () => {
    draw(false);
    if (performance.now() - start < (off ? 520 : 0)) frame = requestAnimationFrame(follow);
    else draw(!reducedMotion());
  };
  if (off && !reducedMotion()) follow(); else draw(!reducedMotion());
}

export function hideThread() {
  current = null;
  cancelAnimationFrame(frame);
  const s = svg();
  if (s) s.innerHTML = '';
}

export function redrawThread() {
  if (current) draw(false);
}
