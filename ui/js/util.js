/* Small helpers shared by the page's modules. */

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
}[c]));

export const fmt = (n) => Number(n || 0).toLocaleString('en-US');
export const secs = (ms) => (ms < 1000 ? `${Math.max(Math.round(ms), 1)} ms` : `${(ms / 1000).toFixed(1)} s`);
export const plural = (n, word, many = `${word}s`) => `${n} ${n === 1 ? word : many}`;
export const ordinal = (n) => {
  const s = n % 100 >= 11 && n % 100 <= 13 ? 'th' : ({ 1: 'st', 2: 'nd', 3: 'rd' }[n % 10] || 'th');
  return `${n}${s}`;
};
export const pct = (x) => (x == null ? '–' : `${Math.round(x * 100)}%`);
export const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
export const wide = () => window.matchMedia('(min-width: 1000px)').matches;

export const store = {
  get(key, fallback) {
    try { const v = localStorage.getItem(key); return v === null ? fallback : JSON.parse(v); } catch (e) { return fallback; }
  },
  set(key, value) {
    try { localStorage.setItem(key, JSON.stringify(value)); } catch (e) { /* private mode: keep going */ }
  },
};

// Same stopwords as eval/answer_checks.py, so "which sentence is the evidence" agrees with the check.
const STOP = new Set(`a about above after again all also am an and any are as at be because been before being
  below between both but by can could did do does doing down during each few for from further had has have having
  he her here hers him his how i if in into is it its just may me might more most my no nor not of off on once only
  or other our out over own same she should so some such than that the their them then there these they this those
  through to too under until up us very was we were what when where which while who whom why will with would you
  your paper papers model models method approach`.split(/\s+/));

export const CITE_RE = /\[(\d+(?:\s*,\s*\d+)*)\]/g;
export const stripCites = (s) => String(s).replace(CITE_RE, ' ');
const stem = (t) => (t.length > 3 && t.endsWith('s') && !t.endsWith('ss') ? t.slice(0, -1) : t);

export const contentWords = (text) => new Set(
  (stripCites(String(text)).toLowerCase().match(/[a-z0-9]+/g) || [])
    .filter((t) => !STOP.has(t) && (t.length > 2 || /^\d+$/.test(t)))
    .map(stem),
);

/** Words for fuzzy matching against PDF text: lower case, letters and digits only. */
export const matchWords = (text) => (String(text).toLowerCase().normalize('NFKD').match(/[a-z0-9]+/g) || [])
  .filter((t) => t.length > 1 || /\d/.test(t));

export const norm = (s) => stripCites(String(s)).toLowerCase().replace(/[^a-z0-9%]+/g, ' ').trim();

export function splitSentences(text) {
  const flat = String(text).replace(/-\s*\n\s*(?=[a-z])/g, '').replace(/\s+/g, ' ').trim();
  return flat.split(/(?<=[.!?])\s+(?=[A-Z0-9(“"])/).filter(Boolean);
}

/** Passage text for reading: join words broken across lines ("de-\ncomposition"). */
export const cleanPassage = (text) => String(text).replace(/(\w)-\s*\n\s*(?=[a-z])/g, '$1').replace(/\s+/g, ' ').trim();

export const FAMILY = { 'RAG methods': 1, Retrieval: 2, Agents: 3, 'Long context': 4, Evaluation: 5, Efficiency: 6 };
export const famVar = (family) => `var(--fam-${FAMILY[family] || 0})`;
/** The badge colour behind a passage number: a step that keeps dark digits readable in both themes. */
export const badgeVar = (family) => `var(--famb-${FAMILY[family] || 0})`;

export function pageLabel(s, long = false) {
  if (!s.page) return '';
  if (s.page === s.end_page || !s.end_page) return long ? `page ${s.page}` : `p. ${s.page}`;
  return long ? `pages ${s.page}–${s.end_page}` : `pp. ${s.page}–${s.end_page}`;
}

export function when(iso) {
  if (!iso) return 'earlier';
  return new Date(iso).toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
}

export function announce(text) {
  const live = document.getElementById('live');
  live.textContent = '';
  setTimeout(() => { live.textContent = text; }, 50);
}

export async function copyToClipboard(text, button) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (err) {
    const ta = document.createElement('textarea');
    ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.append(ta); ta.select(); document.execCommand('copy'); ta.remove();
  }
  if (button) {
    const label = button.textContent;
    button.textContent = 'Copied';
    setTimeout(() => { button.textContent = label; }, 1800);
  }
}

export function download(name, text, type = 'text/markdown') {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

export const slug = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 48) || 'memo';

export const ICON = {
  ok: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8.5l3 3 7-7"/></svg>',
  warn: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 3.5v5.5M8 12.2v.3"/></svg>',
  miss: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4.5 4.5l7 7M11.5 4.5l-7 7"/></svg>',
  up: '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M6 10V2.5M2.8 5.5 6 2.3l3.2 3.2"/></svg>',
  down: '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M6 2v7.5M2.8 6.5 6 9.7l3.2-3.2"/></svg>',
  same: '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2 6h8"/></svg>',
  page: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 1.8h5.2L12.5 5v9.2H4zM9 2v3.3h3.3M6 8.5h4.5M6 11h4.5"/></svg>',
};
