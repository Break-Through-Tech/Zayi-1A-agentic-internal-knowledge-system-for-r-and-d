/* The paper, opened at the cited page, with the passage and the sentence behind the claim
   highlighted. PDF.js renders the page; the highlight is found by matching the words of the
   passage (or sentence) against the page's text, so it works on the real arXiv PDFs. */
import { $, esc, pageLabel, reducedMotion } from './util.js';

const PDFJS = '/ui/vendor/pdfjs/pdf.min.mjs';
const WORKER = '/ui/vendor/pdfjs/pdf.worker.min.mjs';

let libPromise = null;
const docs = new Map(); // paper id -> Promise<PDFDocumentProxy>
const texts = new Map(); // `${id}:${page}` -> Promise<items>

const el = {};
const view = { token: 0, trigger: null, doc: null, paper: null, page: 1, total: 0, marks: null, source: null };

function lib() {
  if (!libPromise) {
    libPromise = import(PDFJS).then((m) => { m.GlobalWorkerOptions.workerSrc = WORKER; return m; });
    libPromise.catch(() => { libPromise = null; });
  }
  return libPromise;
}

function getDoc(paperId) {
  if (!docs.has(paperId)) {
    const p = (async () => {
      const pdfjs = await lib();
      const res = await fetch(`/api/pdf/${encodeURIComponent(paperId)}`);
      if (!res.ok) {
        let msg = '';
        try { msg = (await res.json()).error; } catch (e) { /* not JSON */ }
        throw new Error(msg || `the app answered ${res.status}`);
      }
      const data = new Uint8Array(await res.arrayBuffer());
      return pdfjs.getDocument({ data, isEvalSupported: false }).promise;
    })();
    p.catch(() => docs.delete(paperId));
    docs.set(paperId, p);
  }
  return docs.get(paperId);
}

function pageText(doc, paperId, n) {
  const key = `${paperId}:${n}`;
  if (!texts.has(key)) {
    texts.set(key, doc.getPage(n).then((page) => page.getTextContent()).then((tc) => tc.items.filter((it) => it.str && it.str.trim())));
  }
  return texts.get(key);
}

// ------------------------------------------------------------------ finding the text on the page
const words = (text) => (String(text).toLowerCase().normalize('NFKD').match(/[a-z0-9]+/g) || [])
  .filter((t) => t.length >= 4 || /\d/.test(t));

/** The run of text items that best matches `target`: max-sum run where an item scores
    (its words found in the target) - (its words not found). */
function findRegion(items, target) {
  const want = new Set(words(target));
  if (!want.size || !items.length) return null;
  const toks = items.map((it) => words(it.str));
  let best = { sum: 0, start: -1, end: -1 };
  let cur = 0;
  let start = 0;
  toks.forEach((t, i) => {
    const hit = t.filter((x) => want.has(x)).length;
    const w = hit - (t.length - hit);
    if (cur <= 0) { cur = w; start = i; } else cur += w;
    if (cur > best.sum) best = { sum: cur, start, end: i };
  });
  if (best.start < 0) return null;
  const found = new Set();
  for (let i = best.start; i <= best.end; i += 1) toks[i].forEach((x) => { if (want.has(x)) found.add(x); });
  return { ...best, coverage: found.size / want.size, want };
}

/** Where in an item's string the first (or last) wanted word starts (or ends), as a 0-1 share. */
function edge(str, want, fromEnd) {
  const re = /[A-Za-z0-9À-￿]+/g;
  const spans = [];
  let m;
  while ((m = re.exec(str))) {
    const w = m[0].toLowerCase().normalize('NFKD').replace(/[^a-z0-9]/g, '');
    if (w && want.has(w)) spans.push([m.index, m.index + m[0].length]);
  }
  if (!spans.length || !str.length) return fromEnd ? 1 : 0;
  return fromEnd ? spans[spans.length - 1][1] / str.length : spans[0][0] / str.length;
}

function rects(pdfjs, viewport, items, region) {
  const out = [];
  for (let i = region.start; i <= region.end; i += 1) {
    const it = items[i];
    const tx = pdfjs.Util.transform(viewport.transform, it.transform);
    const h = Math.hypot(tx[2], tx[3]);
    const w = it.width * viewport.scale;
    if (!w || !h) continue;
    const from = i === region.start ? edge(it.str, region.want, false) : 0;
    const to = i === region.end ? edge(it.str, region.want, true) : 1;
    out.push({ x: tx[4] + w * from, y: tx[5] - h * 0.86, w: w * Math.max(to - from, 0.02), h: h * 1.12 });
  }
  // merge pieces of the same line into one stroke
  out.sort((a, b) => a.y - b.y || a.x - b.x);
  const lines = [];
  out.forEach((r) => {
    const last = lines[lines.length - 1];
    if (last && Math.abs(last.y - r.y) < r.h * 0.45 && r.x - (last.x + last.w) < 14) {
      const right = Math.max(last.x + last.w, r.x + r.w);
      last.x = Math.min(last.x, r.x); last.w = right - last.x; last.h = Math.max(last.h, r.h);
    } else lines.push({ ...r });
  });
  return lines;
}

// ------------------------------------------------------------------ the drawer
export function initDrawer() {
  Object.assign(el, {
    drawer: $('#drawer'), scrim: $('#drawerScrim'), body: $('#drawerBody'), title: $('#drawerTitle'), sub: $('#drawerSub'),
    num: $('#drawerNum'), page: $('#drawerPage'), prev: $('#drawerPrev'), next: $('#drawerNext'), arxiv: $('#drawerArxiv'),
    close: $('#drawerClose'), foot: $('#drawerFoot'),
  });
  el.close.addEventListener('click', closeDrawer);
  el.scrim.addEventListener('click', closeDrawer);
  el.prev.addEventListener('click', () => showPage(view.page - 1));
  el.next.addEventListener('click', () => showPage(view.page + 1));
  el.drawer.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { e.stopPropagation(); closeDrawer(); }
    if (e.key === 'ArrowLeft' && !e.target.closest('a, button')) showPage(view.page - 1);
    if (e.key === 'ArrowRight' && !e.target.closest('a, button')) showPage(view.page + 1);
    if (e.key === 'Tab') trapFocus(e);
  });
  window.addEventListener('resize', () => { if (!el.drawer.hidden && view.doc) showPage(view.page, { keepScroll: true }); });
}

export const drawerOpen = () => !el.drawer.hidden;

function trapFocus(e) {
  const f = [...el.drawer.querySelectorAll('button:not([disabled]), a[href], [tabindex="0"], [tabindex="-1"]')]
    .filter((x) => x.offsetParent !== null);
  if (!f.length) return;
  const first = f[0];
  const last = f[f.length - 1];
  if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
  if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
}

/**
 * Open a paper at a passage.
 * @param {object} source  a passage as the app sends it (paper_id, page, end_page, text, short, title, n, pdf)
 * @param {string} [sentence]  the passage sentence behind the claim, to highlight strongly
 */
export async function openPaper(source, sentence = '') {
  const token = ++view.token;
  view.trigger = document.activeElement;
  view.source = source;
  view.paper = source.paper_id;
  view.doc = null;
  view.marks = null;
  el.title.textContent = source.title || source.short;
  el.sub.textContent = [source.short, source.year, pageLabel(source, true)].filter(Boolean).join(', ');
  el.num.hidden = !source.n;
  el.num.textContent = source.n || '';
  el.arxiv.href = source.pdf || `https://arxiv.org/abs/${source.paper_id}`;
  el.page.textContent = '';
  el.prev.disabled = true; el.next.disabled = true;
  el.foot.textContent = '';
  el.body.innerHTML = `<div class="drawer-loading"><div class="page-skeleton"><span></span><span></span><span></span><span></span></div>
    <p>Opening ${esc(source.short)} at ${esc(pageLabel(source, true))}…</p><p class="slow" hidden>The first time, the paper is downloaded from arXiv. This takes a few seconds.</p></div>`;
  const slow = setTimeout(() => { const s = $('.slow', el.body); if (s) s.hidden = false; }, 1500);
  el.scrim.hidden = false;
  el.drawer.hidden = false;
  document.body.classList.add('drawer-on');
  requestAnimationFrame(() => el.drawer.classList.add('open'));
  el.body.focus({ preventScroll: true });

  try {
    const doc = await getDoc(source.paper_id);
    if (token !== view.token) return;
    view.doc = doc;
    view.total = doc.numPages;
    const marks = await locate(doc, source, sentence);
    if (token !== view.token) return;
    view.marks = marks;
    await showPage(marks.page, { first: true });
  } catch (err) {
    if (token !== view.token) return;
    el.body.innerHTML = `<div class="drawer-error"><p><strong>Couldn't open the PDF.</strong> ${esc(err.message || err)}</p>
      <p>The passage is on ${esc(pageLabel(source, true))}. <a href="${esc(source.pdf)}" target="_blank" rel="noopener">Open it on arXiv instead</a>.</p></div>`;
  } finally {
    clearTimeout(slow);
  }
}

/** Which page to show, and which text items to highlight on it. */
async function locate(doc, source, sentence) {
  const total = doc.numPages;
  const first = Math.min(Math.max(source.page || 1, 1), total);
  const last = Math.min(Math.max(source.end_page || first, first), total);
  const pages = [...new Set([first, last, first + 1, first - 1, ...range(first, last)])].filter((p) => p >= 1 && p <= total);
  const target = sentence || source.text;
  let best = null;
  for (const p of pages) {
    const items = await pageText(doc, source.paper_id, p);
    const r = findRegion(items, target);
    const score = r ? r.coverage * Math.min(1, r.sum / 6) : 0;
    if (!best || score > best.score + 0.05) best = { page: p, items, region: r, score };
  }
  const passage = sentence && source.text ? findRegion(best.items, source.text) : null;
  return {
    page: best.page,
    sentence: sentence && best.region && best.region.coverage >= 0.35 ? best.region : null,
    passage: sentence ? (passage && passage.coverage >= 0.3 ? passage : null) : (best.region && best.region.coverage >= 0.3 ? best.region : null),
    expected: first,
  };
}

function range(a, b) { const out = []; for (let i = a; i <= b; i += 1) out.push(i); return out; }

async function showPage(n, { first = false, keepScroll = false } = {}) {
  if (!view.doc || n < 1 || n > view.total) return;
  const token = view.token;
  view.page = n;
  el.page.textContent = `Page ${n} of ${view.total}`;
  el.prev.disabled = n <= 1;
  el.next.disabled = n >= view.total;
  const pdfjs = await lib();
  const page = await view.doc.getPage(n);
  if (token !== view.token) return;
  const width = Math.max(320, el.body.clientWidth - 48);
  const base = page.getViewport({ scale: 1 });
  const viewport = page.getViewport({ scale: width / base.width });
  const ratio = Math.min(window.devicePixelRatio || 1, 2.5);
  const scroll = el.body.scrollTop;

  const wrap = document.createElement('div');
  wrap.className = 'pdf-page';
  wrap.style.width = `${viewport.width}px`;
  wrap.style.height = `${viewport.height}px`;
  const canvas = document.createElement('canvas');
  canvas.width = Math.floor(viewport.width * ratio);
  canvas.height = Math.floor(viewport.height * ratio);
  canvas.style.width = `${viewport.width}px`;
  canvas.style.height = `${viewport.height}px`;
  canvas.setAttribute('aria-label', `${view.source.short}, page ${n}`);
  canvas.setAttribute('role', 'img');
  wrap.append(canvas);
  await page.render({ canvasContext: canvas.getContext('2d'), viewport, transform: ratio !== 1 ? [ratio, 0, 0, ratio, 0, 0] : null }).promise;
  if (token !== view.token) return;

  const marks = view.marks && view.marks.page === n ? view.marks : null;
  let focusRect = null;
  if (marks) {
    const items = await pageText(view.doc, view.paper, n);
    const layer = document.createElement('div');
    layer.className = 'hl-layer';
    const add = (region, kind) => rects(pdfjs, viewport, items, region).map((r, i) => {
      const d = document.createElement('div');
      d.className = `hl ${kind}`;
      Object.assign(d.style, { left: `${r.x - 2}px`, top: `${r.y}px`, width: `${r.w + 4}px`, height: `${r.h}px`, '--i': i });
      layer.append(d);
      return r;
    });
    if (marks.passage) add(marks.passage, 'passage');
    if (marks.sentence) {
      const lines = add(marks.sentence, 'sentence');
      if (lines.length) focusRect = lines[0];
    } else if (marks.passage) {
      const lines = rects(pdfjs, viewport, items, marks.passage);
      if (lines.length) focusRect = lines[0];
    }
    wrap.append(layer);
  }
  el.body.replaceChildren(wrap);
  if (first) {
    el.foot.innerHTML = footNote(marks);
    const top = focusRect ? Math.max(0, focusRect.y - el.body.clientHeight * 0.3) : 0;
    el.body.scrollTo({ top, behavior: 'auto' });
    if (!reducedMotion()) wrap.classList.add('reveal');
  } else if (keepScroll) {
    el.body.scrollTop = scroll;
  } else {
    el.body.scrollTop = 0;
  }
}

function footNote(marks) {
  if (!marks) return '';
  const s = view.source;
  if (marks.sentence) {
    return '<span class="key key-sentence" aria-hidden="true"></span>The sentence behind the claim <span class="key key-passage" aria-hidden="true"></span>The rest of the passage';
  }
  if (marks.passage) return '<span class="key key-passage" aria-hidden="true"></span>The passage the answer used';
  return `Couldn't line up the passage with this PDF's text. It starts on ${esc(pageLabel(s, true))}.`;
}

export function closeDrawer() {
  if (el.drawer.hidden) return;
  view.token += 1;
  el.drawer.classList.remove('open');
  document.body.classList.remove('drawer-on');
  el.scrim.hidden = true;
  const done = () => {
    if (el.drawer.classList.contains('open')) return; // opened again meanwhile
    el.drawer.hidden = true; el.body.replaceChildren();
  };
  if (reducedMotion()) done(); else setTimeout(done, 220);
  if (view.trigger && document.contains(view.trigger)) view.trigger.focus({ preventScroll: true });
}

/** Start loading PDF.js early (for example when an answer shows), so the first click is fast. */
export function preload() { lib().catch(() => {}); }
