/* The night sky behind the dark theme, drawn in code rather than a photo: faint nebula clouds,
   a Milky Way band with dust lanes, about a thousand stars (the brightest with diffraction
   spikes, like a telescope photo) and a few that twinkle. It is painted once, and again only when
   the window changes size, so it costs nothing while you work. The light theme has no sky. */
import { reducedMotion } from './util.js';

const SEED = 1022; // the same sky on every visit
const TWINKLES = 14;
let painted = '';
let timer = 0;

/** A small seeded random number generator (mulberry32). */
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Smooth value noise, summed over octaves (0..1). */
function fbmNoise(rand) {
  const perm = new Uint16Array(512);
  const order = [...Array(256).keys()];
  for (let i = 255; i > 0; i -= 1) {
    const j = Math.floor(rand() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  for (let i = 0; i < 512; i += 1) perm[i] = order[i & 255];
  const vals = Float32Array.from({ length: 256 }, () => rand());
  const v = (x, y) => vals[perm[(x & 255) + perm[y & 255]]];
  const ease = (t) => t * t * (3 - 2 * t);
  const at = (x, y) => {
    const xi = Math.floor(x);
    const yi = Math.floor(y);
    const u = ease(x - xi);
    const w = ease(y - yi);
    const a = v(xi, yi);
    const b = v(xi + 1, yi);
    const c = v(xi, yi + 1);
    const d = v(xi + 1, yi + 1);
    return a + (b - a) * u + (c - a) * w + (a - b - c + d) * u * w;
  };
  return (x, y, octaves = 5) => {
    let sum = 0;
    let amp = 0.5;
    let f = 1;
    let norm = 0;
    for (let o = 0; o < octaves; o += 1) {
      sum += amp * at(x * f, y * f);
      norm += amp;
      amp *= 0.5;
      f *= 2.03;
    }
    return sum / norm;
  };
}

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const mix = (p, q, t) => p.map((c, i) => c + (q[i] - c) * t);

// nebula colours, from cool to warm
const INDIGO = [52, 66, 168];
const VIOLET = [104, 66, 178];
const ROSE = [168, 66, 132];
const TEAL = [36, 128, 150];
const CORE = [214, 176, 136];

function nebulaColour(h) {
  if (h < 0.44) return mix(INDIGO, VIOLET, smooth(0.36, 0.44, h));
  if (h < 0.53) return mix(VIOLET, ROSE, smooth(0.44, 0.53, h));
  return mix(ROSE, TEAL, smooth(0.53, 0.64, h));
}

function paint(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = window.innerWidth;
  const H = window.innerHeight;
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  const ctx = canvas.getContext('2d');
  const rand = rng(SEED);
  const clouds = fbmNoise(rand);
  const hues = fbmNoise(rand);
  const dust = fbmNoise(rand);

  // 1. the dark of space, a touch bluer near the horizon
  const base = ctx.createLinearGradient(0, 0, 0, canvas.height);
  base.addColorStop(0, '#04070D');
  base.addColorStop(0.6, '#070B14');
  base.addColorStop(1, '#0B1222');
  ctx.fillStyle = base;
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // The Milky Way runs from the lower left to the upper right.
  const ax = 0;
  const ay = 0.94 * H;
  const bx = W;
  const by = 0.08 * H;
  const len = Math.hypot(bx - ax, by - ay);
  const band = (px, py) => {
    const cross = Math.abs((bx - ax) * (py - ay) - (by - ay) * (px - ax)) / len;
    const along = ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / (len * len);
    return { d: cross / H, t: along };
  };

  // 2. nebula clouds and dust, worked out at low resolution and drawn soft
  const cw = Math.max(80, Math.round(W / 6));
  const ch = Math.max(60, Math.round(H / 6));
  const glow = new ImageData(cw, ch);
  const dark = new ImageData(cw, ch);
  const aspect = W / H;
  for (let j = 0; j < ch; j += 1) {
    for (let i = 0; i < cw; i += 1) {
      const u = i / (cw - 1);
      const v = j / (ch - 1);
      const x = u * aspect;
      const { d, t } = band(u * W, v * H);
      const inBand = Math.exp(-((d / 0.17) ** 2));
      const core = Math.exp(-(((t - 0.6) / 0.24) ** 2));
      const corner = Math.max(
        Math.exp(-(((u - 0.97) ** 2) + ((v - 0.02) ** 2) * 1.4) / 0.07),
        Math.exp(-(((u - 0.0) ** 2) + ((v - 1.0) ** 2) * 1.4) / 0.06),
      );
      const c = clamp((clouds(x * 2.4, v * 2.4) - 0.36) * 2.2);
      const density = c ** 1.6 * (inBand * (0.55 + 0.45 * core) + corner * 0.8);
      let rgb = nebulaColour(hues(x * 1.3 + 11, v * 1.3 + 5, 4));
      rgb = mix(rgb, CORE, clamp(core * inBand * inBand * 0.55));
      const k = (j * cw + i) * 4;
      glow.data[k] = rgb[0];
      glow.data[k + 1] = rgb[1];
      glow.data[k + 2] = rgb[2];
      glow.data[k + 3] = Math.round(clamp(density * 0.62) * 255);
      const lane = smooth(0.5, 0.66, dust(x * 5.2 + 3, v * 5.2 + 9, 4)) * inBand * (0.4 + 0.6 * core);
      dark.data[k] = 3;
      dark.data[k + 1] = 5;
      dark.data[k + 2] = 11;
      dark.data[k + 3] = Math.round(clamp(lane * 0.7) * 255);
    }
  }
  const layer = (img) => {
    const c = document.createElement('canvas');
    c.width = img.width;
    c.height = img.height;
    c.getContext('2d').putImageData(img, 0, 0);
    return c;
  };
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.globalCompositeOperation = 'screen';
  ctx.drawImage(layer(glow), 0, 0, canvas.width, canvas.height);
  ctx.globalCompositeOperation = 'source-over';
  ctx.drawImage(layer(dark), 0, 0, canvas.width, canvas.height);

  // 3. stars: most faint, a few bright; more of them along the Milky Way
  const count = Math.min(2400, Math.round((W * H) / 1300));
  const stars = [];
  for (let n = 0; n < count; n += 1) {
    let x;
    let y;
    if (rand() < 0.4) {
      const t = rand() * 1.1 - 0.05;
      const g = (rand() + rand() + rand() - 1.5) * 0.2 * H; // roughly gaussian across the band
      const nx = -(by - ay) / len;
      const ny = (bx - ax) / len;
      x = ax + (bx - ax) * t + nx * g;
      y = ay + (by - ay) * t + ny * g;
    } else {
      x = rand() * W;
      y = rand() * H;
    }
    const b = rand() ** 3.2;
    const pick = rand();
    const colour = pick < 0.58 ? '#F4F6FF' : pick < 0.84 ? '#CFDDFF' : pick < 0.95 ? '#FFE9CC' : '#FFC79E';
    stars.push({ x, y, b, colour });
  }
  stars.sort((p, q) => p.b - q.b);
  // Diffraction spikes only at the edges of the screen, never behind the text you are reading.
  const edge = (s) => s.y < 0.16 * H || s.x < 0.06 * W || s.x > 0.94 * W || s.y > 0.9 * H;
  const brightest = new Set(stars.filter(edge).slice(-5));
  const twinkle = stars.filter((s) => s.b > 0.32 && s.b < 0.85).filter(() => rand() < 0.5).slice(0, TWINKLES);
  const skip = new Set(twinkle);

  for (const s of stars) {
    if (skip.has(s)) continue;
    const x = s.x * dpr;
    const y = s.y * dpr;
    const r = (0.32 + s.b * 1.25) * dpr;
    ctx.globalAlpha = 0.2 + 0.8 * s.b;
    ctx.fillStyle = s.colour;
    if (r < 0.9 * dpr) {
      ctx.fillRect(x - r, y - r, r * 2, r * 2);
    } else {
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fill();
    }
    if (s.b > 0.55 && (edge(s) || s.b < 0.9)) {
      const halo = ctx.createRadialGradient(x, y, 0, x, y, r * 5);
      halo.addColorStop(0, s.colour);
      halo.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.globalAlpha = 0.2 * s.b;
      ctx.fillStyle = halo;
      ctx.fillRect(x - r * 5, y - r * 5, r * 10, r * 10);
    }
    if (brightest.has(s)) {
      const reach = (12 + 26 * s.b) * dpr;
      ctx.globalAlpha = 0.5;
      ctx.lineWidth = 0.9 * dpr;
      for (const [dx, dy] of [[1, 0], [0, 1]]) {
        const spike = ctx.createLinearGradient(x - dx * reach, y - dy * reach, x + dx * reach, y + dy * reach);
        spike.addColorStop(0, 'rgba(220,230,255,0)');
        spike.addColorStop(0.5, s.colour);
        spike.addColorStop(1, 'rgba(220,230,255,0)');
        ctx.strokeStyle = spike;
        ctx.beginPath();
        ctx.moveTo(x - dx * reach, y - dy * reach);
        ctx.lineTo(x + dx * reach, y + dy * reach);
        ctx.stroke();
      }
    }
  }
  ctx.globalAlpha = 1;
  return twinkle.map((s) => ({ x: s.x, y: s.y, size: 1.4 + s.b * 2.2, colour: s.colour }));
}

function placeTwinkles(box, list) {
  const rand = rng(SEED + 7);
  box.innerHTML = list.map((s) => {
    const dur = (3.4 + rand() * 3.8).toFixed(2);
    const delay = (-rand() * 7).toFixed(2);
    return `<span style="left:${s.x.toFixed(1)}px;top:${s.y.toFixed(1)}px;width:${s.size.toFixed(1)}px;height:${s.size.toFixed(1)}px;--c:${s.colour};animation-duration:${dur}s;animation-delay:${delay}s"></span>`;
  }).join('');
}

const isDark = () => document.documentElement.dataset.theme === 'dark';

/** Paint the sky if the dark theme is on and the window size changed enough to need it. */
export function updateSky(force = false) {
  const canvas = document.getElementById('sky');
  const box = document.getElementById('twinkles');
  if (!canvas || !isDark()) return;
  const [pw, ph] = painted ? painted.split('x').map(Number) : [0, 0];
  const w = window.innerWidth;
  const h = window.innerHeight;
  if (!force && painted && Math.abs(pw - w) < 2 && Math.abs(ph - h) < 140) return;
  painted = `${w}x${h}`;
  let list = [];
  try {
    list = paint(canvas);
  } catch (err) { // a sky is decoration: never let it break the page
    console.warn('Could not draw the night sky', err);
    return;
  }
  placeTwinkles(box, list);
  box.classList.toggle('still', reducedMotion());
  requestAnimationFrame(() => canvas.classList.add('ready'));
}

export function initSky() {
  updateSky();
  window.addEventListener('resize', () => {
    clearTimeout(timer);
    timer = setTimeout(() => updateSky(), 220);
  });
}
