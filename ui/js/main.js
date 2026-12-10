/* Zayi Research Desk: the page.
   Talks to app.py: GET /api/info, GET /api/status, POST /api/ask (a stream of events),
   POST /api/check, GET /api/pdf/<id>, GET /api/eval. */
import {
  $, $$, ICON, announce, clothVar, contentWords, copyToClipboard, CITE_RE, download, esc, famVar, fmt,
  norm, ordinal, pageLabel, pct, plural, reducedMotion, secs, slug, splitSentences, store, when, wide,
} from './util.js';
import { renderMarkdown } from './markdown.js';
import { diffHtml } from './diff.js';
import { closeDrawer, drawerOpen, initDrawer, openPaper, preload } from './pdfview.js';
import { hideThread, redrawThread, showThread } from './thread.js';
import { renderEval } from './evalview.js';

const MODE = {
  answer: { hint: 'A short answer with a citation after every claim.', button: 'Ask', kind: 'Answer', examples: 'Try a question' },
  memo: { hint: 'A five-part triage memo you can edit, send back with notes, and approve.', button: 'Draft memo', kind: 'Triage memo', examples: 'Try a memo topic' },
  search: { hint: 'The best-matching passages, ranked. Makes no Gemini request.', button: 'Find passages', kind: 'Passages', examples: 'Try a question' },
};
const COVER = { strong: 'Strong match', partial: 'Partial match', none: 'No good match' };

const els = {
  form: $('#askForm'), q: $('#question'), ask: $('#askBtn'), hint: $('#modeHint'), usage: $('#usage'),
  modes: $$('.mode'), scopeBtn: $('#scopeBtn'), scopeLabel: $('#scopeLabel'), k: $('#kSelect'), rerank: $('#rerank'),
  library: $('#library'), libraryNote: $('#libraryNote'), paperIndex: $('#paperIndex'), clearScope: $('#clearScope'),
  hero: $('#hero'), lede: $('#lede'), shelf: $('#shelfBooks'), shelfNote: $('#shelfNote'), shelfLegend: $('#shelfLegend'),
  examples: $('#examples'), examplesTitle: $('#examplesTitle'), exampleList: $('#exampleList'), howto: $('#howto'),
  results: $('#results'), trace: $('#trace'), grid: $('#resultsGrid'), banner: $('#banner'),
  sheet: $('#sheet'), kind: $('#sheetKind'), question: $('#sheetQuestion'), meta: $('#sheetMeta'),
  prose: $('#prose'), actions: $('#sheetActions'), check: $('#check'), review: $('#review'), stamp: $('#stamp'),
  related: $('#related'), printSources: $('#printSources'),
  margin: $('#margin'), marginNote: $('#marginNote'), passages: $('#passages'), uncited: $('#uncited'),
  popover: $('#popover'), status: $('#status'),
  historyBtn: $('#historyBtn'), historyMenu: $('#historyMenu'), themeBtn: $('#themeBtn'), foot: $('#foot'),
  evalBody: $('#evalBody'),
};

const state = {
  info: null,
  mode: 'answer',
  selected: new Set(),
  controller: null,
  run: null,
  hideTimer: null,
  leaveTimer: null,
  view: 'ask',
};

/** Every rendered answer registers its passages here, so its citation chips know what they point at. */
const docs = new Map();

function registerDoc(doc) {
  doc.sentences = doc.sources.map((s) => splitSentences(s.text));
  docs.set(doc.id, doc);
  return doc;
}

// ------------------------------------------------------------ start up
async function init() {
  applyTheme(store.get('zayi.theme', null));
  initDrawer();
  bindEvents();
  setMode('answer');
  try {
    const res = await fetch('/api/info');
    state.info = await res.json();
  } catch (err) {
    showBanner('Could not reach the app server. Check that python app.py is still running, then reload.');
    setStatus('error', 'Server not reachable');
    return;
  }
  const n = state.info.papers.length;
  const touch = window.matchMedia('(hover: none)').matches;
  els.lede.textContent = touch
    ? `Answers and triage memos built only from ${n} machine learning papers. Tap a citation to see the sentence it rests on and open that page of the paper.`
    : `Answers and triage memos built only from ${n} machine learning papers. Hover a citation to see the sentence it rests on, or click it to open that page of the paper.`;
  renderShelf();
  renderLibrary();
  renderExamples();
  renderFooter();
  updateScope();
  pollStatus();
  route();
}

function bindEvents() {
  els.form.addEventListener('submit', (e) => {
    e.preventDefault();
    if (state.controller) stopRun(); else ask();
  });
  els.q.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); els.form.requestSubmit(); }
  });
  els.q.addEventListener('input', autosize);
  els.modes.forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode)));
  els.modes.forEach((b) => b.addEventListener('keydown', (e) => {
    if (!['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
    const i = els.modes.indexOf(b) + (e.key === 'ArrowRight' ? 1 : -1);
    const next = els.modes[(i + els.modes.length) % els.modes.length];
    setMode(next.dataset.mode); next.focus();
  }));
  els.scopeBtn.addEventListener('click', () => toggleLibrary());
  els.clearScope.addEventListener('click', () => { state.selected.clear(); updateScope(); });
  els.paperIndex.addEventListener('click', (e) => {
    const b = e.target.closest('.paper'); if (b) togglePaper(b.dataset.id);
  });
  els.shelf.addEventListener('click', (e) => {
    const b = e.target.closest('.spine'); if (b) togglePaper(b.dataset.id);
  });
  els.exampleList.addEventListener('click', (e) => {
    const b = e.target.closest('.example'); if (!b) return;
    els.q.value = b.dataset.q; autosize(); ask();
  });
  els.themeBtn.addEventListener('click', () => {
    const next = isDark() ? 'light' : 'dark';
    store.set('zayi.theme', next); applyTheme(next);
  });
  els.historyBtn.addEventListener('click', toggleHistory);
  els.historyMenu.addEventListener('click', (e) => {
    const item = e.target.closest('[data-q]');
    if (item) {
      setView('ask');
      els.q.value = item.dataset.q; autosize(); setMode(item.dataset.mode || 'answer');
      closeMenus(); els.q.focus();
    } else if (e.target.closest('[data-act="clear-history"]')) {
      store.set('zayi.history', []); closeMenus();
    }
  });

  // citations, flags and passages, in the answer and in the test results
  document.addEventListener('mouseover', (e) => {
    if (touchOnly()) return; // on touch screens a tap opens the popover (see the click handler)
    const chip = e.target.closest('.cite[data-n], .pen');
    if (chip) { clearTimeout(state.leaveTimer); hoverChip(chip); }
  });
  document.addEventListener('mouseout', (e) => {
    if (touchOnly()) return; // a tap sends stray mouse events; the popover closes on a tap elsewhere
    const chip = e.target.closest('.cite[data-n], .pen');
    if (chip && !chip.contains(e.relatedTarget)) leaveChip();
  });
  document.addEventListener('focusin', (e) => {
    if (touchOnly()) return;
    const chip = e.target.closest('.cite[data-n], .pen');
    if (chip) hoverChip(chip);
  });
  document.addEventListener('focusout', (e) => {
    if (touchOnly()) return;
    if (e.target.closest('.cite[data-n], .pen') && !els.popover.contains(e.relatedTarget)) leaveChip();
  });
  document.addEventListener('click', (e) => {
    const chip = e.target.closest('.cite[data-n]');
    if (chip) {
      e.preventDefault();
      // On touch screens the first tap shows the sentence; "View page" opens the paper.
      if (touchOnly() && !wide()) { openPopoverFor(chip); return; }
      openChip(chip);
      return;
    }
    const pen = e.target.closest('.pen');
    if (pen) { openPopoverFor(pen); return; }
    const view = e.target.closest('[data-act="view-page"]');
    if (view) { viewPassage(view); return; }
    const more = e.target.closest('.p-expand');
    if (more) { expandPassage(more); return; }
    if (!e.target.closest('.menu-wrap')) closeMenus();
    if (!e.target.closest('.popover, .cite, .pen')) hidePopover();
  });
  els.popover.addEventListener('mouseenter', () => { clearTimeout(state.hideTimer); clearTimeout(state.leaveTimer); });
  els.popover.addEventListener('mouseleave', scheduleHide);
  els.popover.addEventListener('click', (e) => {
    const go = e.target.closest('[data-act="goto"]');
    if (go) { goToPassage(docs.get(go.dataset.doc), +go.dataset.n, +go.dataset.ei); hidePopover(false); }
  });
  els.uncited.addEventListener('click', (e) => {
    const b = e.target.closest('[data-act="toggle-uncited"]'); if (!b) return;
    const open = els.passages.classList.toggle('show-uncited');
    b.setAttribute('aria-expanded', String(open));
    b.textContent = open ? 'Hide the passages that weren\'t cited' : uncitedLabel();
    requestAnimationFrame(redrawThread);
  });
  [els.actions, els.meta, els.banner, els.review, els.check, els.prose, els.related].forEach((x) => x.addEventListener('click', onAction));

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      if (drawerOpen()) { closeDrawer(); return; }
      hidePopover(); closeMenus(); hideThread();
    }
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || '');
    if (e.key === '/' && !typing && !drawerOpen()) { e.preventDefault(); setView('ask'); els.q.focus(); }
  });
  els.margin.addEventListener('scroll', redrawThread, { passive: true });
  window.addEventListener('scroll', () => { redrawThread(); if (!els.popover.hidden && !els.popover.classList.contains('sheet-mode')) hidePopover(); }, { passive: true });
  window.addEventListener('resize', () => { hidePopover(); hideThread(); });
  window.addEventListener('hashchange', route);
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener?.('change', () => applyTheme(store.get('zayi.theme', null)));
}

// Was the last press a finger? Then the mouse events that follow it are emulated, and a tap
// (not hovering) opens a citation's popover.
let lastPointer = 'mouse';
document.addEventListener('pointerdown', (e) => { lastPointer = e.pointerType || 'mouse'; }, true);
const touchOnly = () => lastPointer === 'touch' || window.matchMedia('(hover: none)').matches;

function autosize() {
  els.q.style.height = 'auto';
  els.q.style.height = `${Math.min(els.q.scrollHeight + 2, 220)}px`;
}

// ------------------------------------------------------------ views
function route() {
  setView(location.hash === '#results' ? 'results' : 'ask', false);
}

function setView(view, updateHash = true) {
  state.view = view;
  $$('.view').forEach((v) => { v.hidden = v.dataset.view !== view; });
  $$('.view-link').forEach((a) => {
    if (a.dataset.view === view) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
  hidePopover(false); hideThread();
  if (updateHash && location.hash !== `#${view}`) history.replaceState(null, '', view === 'results' ? '#results' : '#ask');
  if (view === 'results' && state.info) {
    renderEval(els.evalBody, { info: state.info, registerDoc, askInDesk, passageHtml });
  }
}

function askInDesk(question) {
  setView('ask');
  setMode('answer');
  els.q.value = question;
  autosize();
  els.q.focus();
  els.hint.textContent = 'Press Ask to run it with the current pipeline (one Gemini request).';
}

// ------------------------------------------------------------ theme, status, footer
function isDark() {
  const t = document.documentElement.dataset.theme;
  return t ? t === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches;
}
function applyTheme(theme) {
  if (theme) document.documentElement.dataset.theme = theme; else delete document.documentElement.dataset.theme;
  const dark = isDark();
  document.documentElement.classList.toggle('is-dark', dark);
  els.themeBtn.setAttribute('aria-label', dark ? 'Switch to light theme' : 'Switch to dark theme');
  els.themeBtn.setAttribute('aria-pressed', String(dark));
}

function setStatus(kind, text, title = '') {
  els.status.dataset.state = kind;
  els.status.innerHTML = `<span class="status-text">${esc(text)}</span>`;
  els.status.title = title || text;
}

async function pollStatus() {
  let s;
  try { s = await (await fetch('/api/status')).json(); } catch (err) {
    setStatus('error', 'Server not reachable'); setTimeout(pollStatus, 3000); return;
  }
  const fake = state.info?.fake;
  showUsage(s.gemini_today);
  if (s.ready) {
    setStatus('ready', fake ? 'Ready, test mode' : 'Ready',
      fake ? 'Answers are placeholders quoted from the passages. No Gemini requests.'
        : `Search models loaded, ${fmt(s.passages)} passages indexed.`);
  } else if (s.stage === 'Error') {
    setStatus('error', s.kind === 'store' ? 'Index not built' : 'Models failed to load', s.error);
    if (s.error) showBanner(s.error);
  } else {
    setStatus('loading', `${s.stage}…`, 'Loading the search models so the first question is fast.');
    setTimeout(pollStatus, 1200);
  }
}

function showUsage(n) {
  if (state.info?.fake || n == null) { els.usage.hidden = true; return; }
  const limit = state.info?.daily_limit || 20;
  els.usage.hidden = false;
  els.usage.dataset.level = n >= limit ? 'out' : n >= limit - 4 ? 'low' : 'ok';
  els.usage.textContent = `Gemini today: ${n} of ${limit} free requests`;
  els.usage.title = 'Answers this app had Gemini write today (Pacific time). Requests from other scripts, like the evaluation, also count toward the limit.';
}

async function refreshUsage() {
  try { showUsage((await (await fetch('/api/status')).json()).gemini_today); } catch (e) { /* keep the old number */ }
}

function renderFooter() {
  const i = state.info;
  els.foot.innerHTML = `<p>Search and reranking run on this computer with ${esc(i.embedder)} and ${esc(i.reranker)}, so they use no quota.
    Answers and memos are written by ${esc(i.model)}. ${i.papers.length} papers, ${fmt(i.pages)} pages, ${fmt(i.passages)} passages.
    Built by Zayi 1A for Break Through Tech AI Studio.</p>`;
}

// ------------------------------------------------------------ modes, scope, shelf, library, examples, history
function setMode(mode) {
  state.mode = mode;
  els.modes.forEach((b) => {
    const on = b.dataset.mode === mode;
    b.setAttribute('aria-checked', String(on)); b.tabIndex = on ? 0 : -1;
  });
  els.hint.textContent = MODE[mode].hint;
  if (!state.controller) els.ask.textContent = MODE[mode].button;
  els.q.placeholder = mode === 'memo' ? 'Is FlashAttention worth adopting for long-context training?' : 'How does LoRA cut the number of trainable parameters?';
  if (state.info) renderExamples();
}

function renderShelf() {
  const papers = state.info.papers;
  const most = Math.max(...papers.map((p) => p.pages || 10));
  els.shelf.innerHTML = papers.map((p, i) => {
    const w = Math.round(24 + 38 * ((p.pages || 10) / most));
    const h = 168 + ((i * 7) % 3) * 6 - (p.family === 'Efficiency' ? 6 : 0);
    return `<button type="button" class="spine${p.short.length > 11 ? ' long' : ''}" data-id="${esc(p.id)}" aria-pressed="false"
        style="--fam:${famVar(p.family)}; --cloth:${clothVar(p.family)}; --w:${w}px; --h:${h}px; --i:${i}" title="${esc(p.title)}, ${p.year}, ${p.pages} pages">
        <span class="spine-band" aria-hidden="true"></span>
        <span class="spine-name">${esc(p.short)}</span>
        <span class="spine-year" aria-hidden="true">${String(p.year).slice(2)}</span>
        <span class="visually-hidden">: ${esc(p.title)}, ${p.year}, ${p.pages} pages</span>
      </button>`;
  }).join('');
  const families = [...new Set(papers.map((p) => p.family))];
  els.shelfLegend.innerHTML = families.map((f) => `<li><span class="swatch" style="--fam:${famVar(f)}" aria-hidden="true"></span>${esc(f)}</li>`).join('');
}

function renderLibrary() {
  els.paperIndex.innerHTML = state.info.papers.map((p) => `
    <li><button type="button" class="paper" data-id="${esc(p.id)}" aria-pressed="false" style="--fam:${famVar(p.family)}">
      <span class="paper-check" aria-hidden="true"></span>
      <span class="paper-name">${esc(p.short)}</span>
      <span class="paper-year">${p.year || ''}</span>
      <span class="paper-title">${esc(p.title)}, ${p.pages} pages</span>
    </button></li>`).join('');
}

function togglePaper(id) {
  if (state.selected.has(id)) state.selected.delete(id); else state.selected.add(id);
  updateScope();
}

function selectedPapers() {
  return state.info ? state.info.papers.filter((p) => state.selected.has(p.id)) : [];
}

function listNames(names) {
  if (names.length <= 2) return names.join(' and ');
  return `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`;
}

function updateScope() {
  if (!state.info) return;
  const total = state.info.papers.length;
  if (selectedPapers().length === total) state.selected.clear();
  const chosen = selectedPapers();
  const n = chosen.length;
  els.scopeLabel.textContent = n === 0 ? `All ${total} papers` : n === 1 ? chosen[0].short : `${n} papers`;
  els.libraryNote.textContent = n === 0 ? `Searching all ${total} papers.` : `Searching ${listNames(chosen.map((p) => p.short))}.`;
  els.shelfNote.textContent = n === 0
    ? 'Thicker spine, longer paper. Pick spines to search only those papers.'
    : `Searching ${listNames(chosen.map((p) => p.short))}. Click a spine again to put it back.`;
  els.clearScope.hidden = n === 0;
  els.shelf.classList.toggle('scoped', n > 0);
  $$('.paper', els.paperIndex).forEach((b) => b.setAttribute('aria-pressed', String(state.selected.has(b.dataset.id))));
  $$('.spine', els.shelf).forEach((b) => b.setAttribute('aria-pressed', String(state.selected.has(b.dataset.id))));
}

function toggleLibrary(force) {
  const show = force ?? els.library.hidden;
  if (show) closeMenus();
  els.library.hidden = !show;
  els.scopeBtn.setAttribute('aria-expanded', String(show));
}

function renderExamples() {
  const list = state.mode === 'memo' ? state.info.memo_examples : state.info.examples;
  els.examplesTitle.textContent = MODE[state.mode].examples;
  const fam = Object.fromEntries(state.info.papers.map((p) => [p.short, p.family]));
  els.exampleList.innerHTML = list.map((x) => `
    <li><button type="button" class="example" data-q="${esc(x.question)}" style="--fam:${famVar(fam[x.paper])}">
      <span class="example-q">${esc(x.question)}</span><span class="example-paper">${esc(x.paper)}</span>
    </button></li>`).join('');
}

function rememberQuestion(question, mode) {
  const list = store.get('zayi.history', []).filter((h) => h.q !== question);
  list.unshift({ q: question, mode, at: Date.now() });
  store.set('zayi.history', list.slice(0, 12));
}

function toggleHistory() {
  if (!els.historyMenu.hidden) { closeMenus(); return; }
  closeMenus();
  const list = store.get('zayi.history', []);
  els.historyMenu.innerHTML = list.length
    ? list.map((h) => `<button type="button" class="menu-item" data-q="${esc(h.q)}" data-mode="${esc(h.mode)}">
        <span class="menu-q">${esc(h.q)}</span>
        <span class="menu-sub">${esc(MODE[h.mode]?.kind || 'Answer')}, ${esc(when(new Date(h.at).toISOString()))}</span>
      </button>`).join('') + '<div class="menu-foot"><button type="button" class="link" data-act="clear-history">Clear recent questions</button></div>'
    : '<p class="menu-empty">Questions you ask will show up here.</p>';
  els.historyMenu.hidden = false;
  els.historyBtn.setAttribute('aria-expanded', 'true');
}

function closeMenus() {
  els.historyMenu.hidden = true;
  els.historyBtn.setAttribute('aria-expanded', 'false');
  els.library.hidden = true;
  els.scopeBtn.setAttribute('aria-expanded', 'false');
}

// ------------------------------------------------------------ asking
function ask(extra = {}) {
  const question = (extra.question ?? els.q.value).trim();
  if (!question) { els.q.focus(); els.hint.textContent = 'Type a question first.'; return; }
  const base = extra.reuse ? state.run : null;
  const payload = {
    question,
    mode: extra.mode || state.mode,
    k: base ? base.k : +els.k.value,
    rerank: base ? base.rerank : els.rerank.checked,
    papers: base ? base.papers : [...state.selected],
    fresh: !!extra.fresh,
    force: !!extra.force,
  };
  if (extra.notes) { payload.notes = extra.notes; payload.draft = extra.draft; }
  start(payload, extra);
}

function stopRun() {
  if (state.controller) state.controller.abort();
}

async function start(payload, extra) {
  if (state.controller) state.controller.abort();
  hidePopover(false);
  hideThread();
  closeMenus();
  const ctrl = new AbortController();
  state.controller = ctrl;
  const memo = extra.keepMemo && state.run?.memo ? state.run.memo : { revision: 0, notes: [], drafts: [] };
  state.run = {
    ...payload, sources: [], ctx: [], answer: null, checks: null, error: null, gate: null, coverage: null,
    streamText: '', memo, approved: null, timers: {}, prevText: extra.prevText || null, revisionKind: extra.revisionKind || null,
    editing: false, showDiff: false,
  };
  els.ask.textContent = 'Stop'; els.ask.classList.add('stop');
  showResults(payload);

  try {
    const res = await fetch('/api/ask', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload), signal: ctrl.signal,
    });
    if (!res.ok || !res.body) throw new Error(`the server answered ${res.status}`);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let cut;
      while ((cut = buffer.indexOf('\n\n')) >= 0) {
        const block = buffer.slice(0, cut);
        buffer = buffer.slice(cut + 2);
        const data = block.split('\n').filter((l) => l.startsWith('data: ')).map((l) => l.slice(6)).join('\n');
        if (data && state.controller === ctrl) {
          try { onEvent(JSON.parse(data)); } catch (err) { console.error('Could not draw event', err); }
        }
      }
    }
  } catch (err) {
    if (state.controller !== ctrl) return; // replaced by a newer question
    if (err.name === 'AbortError') showBanner('Stopped. Ask again whenever you are ready.', 'info');
    else showBanner(`Lost the connection to the app (${err.message}). Check that python app.py is still running, then try again.`);
    if (!state.run.answer && !state.run.gate && state.run.mode !== 'search') {
      els.prose.classList.remove('streaming');
      els.prose.innerHTML = '<p class="empty-answer">No answer this time.</p>';
    }
  } finally {
    if (state.controller === ctrl) {
      state.controller = null;
      els.ask.classList.remove('stop'); els.ask.textContent = MODE[state.mode].button;
      settleTrace();
      refreshUsage();
    }
  }
}

function showResults(p) {
  document.body.classList.add('results-on');
  els.hero.hidden = true;
  els.examples.hidden = true;
  els.howto.hidden = true;
  els.results.hidden = false;
  hideBanner();
  els.grid.classList.toggle('search-only', p.mode === 'search');
  els.sheet.classList.toggle('is-memo', p.mode === 'memo');
  const r = state.run;
  els.kind.textContent = sheetKind(p);
  els.question.textContent = p.question;
  els.meta.textContent = '';
  els.prose.className = `prose${p.mode === 'memo' ? ' memo' : ''}`;
  els.prose.innerHTML = '<div class="skeleton" aria-hidden="true"><span></span><span></span><span></span></div>';
  els.actions.innerHTML = '';
  els.check.hidden = true; els.check.innerHTML = '';
  els.review.hidden = true; els.review.innerHTML = '';
  els.related.hidden = true; els.related.innerHTML = '';
  els.printSources.innerHTML = '';
  els.stamp.hidden = true;
  els.marginNote.innerHTML = '';
  els.uncited.hidden = true;
  els.passages.classList.remove('show-uncited', 'has-cites');
  els.passages.innerHTML = Array.from({ length: Math.min(p.k, 4) }, () => '<li class="skeleton-passage"><div class="skeleton"><span></span><span></span><span></span></div></li>').join('');
  buildTrace(p);
  autosize();
  els.results.scrollIntoView({ block: 'start', behavior: reducedMotion() ? 'auto' : 'smooth' });
}

function sheetKind(p) {
  const r = state.run;
  if (p.mode === 'memo') return r.memo.revision ? `${MODE.memo.kind}, draft ${r.memo.revision + 1}` : MODE.memo.kind;
  if (p.notes) return 'Answer, fixed';
  return MODE[p.mode].kind;
}

// ------------------------------------------------------------ events from the server
function onEvent(ev) {
  const r = state.run;
  switch (ev.type) {
    case 'start':
      r.question = ev.question;
      if (!ev.revision) rememberQuestion(ev.question, ev.mode);
      break;
    case 'step':
      updateStep(ev);
      break;
    case 'notice':
      showBanner(ev.message, 'info');
      break;
    case 'sources':
      r.sources = ev.sources;
      r.reranked = ev.reranked;
      registerDoc({ id: 'main', sources: r.sources, ctx: [], root: els.passages, clip: els.margin });
      renderPassages();
      if (r.mode === 'search') announce(`${plural(ev.sources.length, 'passage')} found.`);
      preload();
      break;
    case 'coverage':
      r.coverage = ev;
      renderMarginNote();
      break;
    case 'gate':
      r.gate = ev;
      renderGate();
      break;
    case 'delta':
      r.streamText += ev.text;
      scheduleStream();
      break;
    case 'answer':
      r.answer = ev;
      if (r.mode === 'memo') {
        r.memo.drafts.push({ text: ev.text, label: `Draft ${r.memo.revision + 1}`, note: r.memo.pendingNote || '', at: Date.now() });
        r.memo.pendingNote = '';
      }
      renderAnswer();
      break;
    case 'checks':
      r.checks = ev;
      renderChecks();
      applyFlags();
      announce(`${r.mode === 'memo' ? 'Memo' : 'Answer'} ready. ${ev.supported} of ${ev.claims} sentences match the passage they cite.`);
      break;
    case 'error':
      r.error = ev;
      renderError(ev);
      break;
    case 'done':
      r.totalMs = ev.ms;
      break;
    default:
      break;
  }
}

// ------------------------------------------------------------ trace
function stepLabel(id, p) {
  const pool = state.info?.pool ?? 20;
  const scoped = state.info ? state.info.papers.filter((x) => p.papers.includes(x.id)) : [];
  const passages = scoped.length ? scoped.reduce((a, x) => a + x.passages, 0) : state.info?.passages;
  const write = p.mode === 'memo' ? (p.notes ? 'Revise the memo' : 'Draft the memo') : (p.notes ? 'Fix the answer' : 'Write the answer');
  return {
    search: scoped.length === 1 ? `Search ${scoped[0].short} (${fmt(passages)} passages)` : `Search ${fmt(passages)} passages`,
    rerank: `Rerank the top ${pool}`,
    cover: 'Check the papers cover it',
    write,
    check: 'Check citations',
  }[id];
}

function buildTrace(p) {
  const ids = ['search'];
  if (p.rerank) ids.push('rerank');
  if (p.mode !== 'search') ids.push(...(p.rerank ? ['cover'] : []), 'write', 'check');
  els.trace.style.setProperty('--n', ids.length);
  els.trace.innerHTML = ids.map((id) => `
    <li class="step" data-step="${id}" data-state="pending">
      <span class="step-dot" aria-hidden="true"></span>
      <span class="step-body"><span class="step-label">${esc(stepLabel(id, p))}</span><span class="step-detail"></span></span>
      <span class="step-time"></span>
    </li>`).join('');
}

function updateStep(ev) {
  const li = $(`.step[data-step="${ev.id}"]`, els.trace);
  if (!li) return;
  const timers = state.run.timers;
  clearInterval(timers[ev.id]);
  li.dataset.state = ev.state;
  const detail = $('.step-detail', li);
  const time = $('.step-time', li);
  if (ev.state === 'running') {
    const t0 = performance.now();
    detail.textContent = ev.detail || '';
    timers[ev.id] = setInterval(() => { time.textContent = secs(performance.now() - t0); }, 100);
  } else if (ev.state === 'cached') {
    detail.textContent = ev.id === 'write' ? 'Saved answer, no request' : 'Saved';
    time.textContent = '';
  } else if (ev.state === 'failed') {
    detail.textContent = 'Did not finish';
  } else {
    if (ev.detail) detail.textContent = ev.detail;
    if (typeof ev.ms === 'number' && ev.id !== 'cover') time.textContent = secs(ev.ms);
    if (ev.id === 'write') state.run.writeMs = ev.ms;
    if (ev.id === 'cover') li.dataset.level = state.run.coverage?.level || '';
  }
}

function skipSteps(ids, why) {
  ids.forEach((id) => {
    const li = $(`.step[data-step="${id}"]`, els.trace);
    if (li) { li.dataset.state = 'skipped'; $('.step-detail', li).textContent = why; }
  });
}

function settleTrace() {
  if (!state.run) return;
  Object.values(state.run.timers).forEach(clearInterval);
  $$('.step[data-state="running"]', els.trace).forEach((li) => { li.dataset.state = 'stopped'; });
}

// ------------------------------------------------------------ passages
function queryTerms(question) {
  return [...contentWords(question)].filter((t) => t.length >= 4 && t !== 'quot');
}

function highlightTerms(escaped, terms) {
  if (!terms.length) return escaped;
  const re = new RegExp(`\\b(${terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')})[a-z]*`, 'gi');
  return escaped.replace(re, '<b class="q">$&</b>');
}

function moveHtml(s) {
  if (s.search_rank > s.n) return `<span class="p-move up">${ICON.up}Up from ${ordinal(s.search_rank)} in search</span>`;
  if (s.search_rank < s.n) return `<span class="p-move">${ICON.down}Down from ${ordinal(s.search_rank)}</span>`;
  return `<span class="p-move">${ICON.same}Also ${ordinal(s.n)} in search</span>`;
}

function matchHtml(s) {
  if (s.match == null) return '';
  const v = Math.max(0.02, Math.min(1, s.match));
  return `<span class="p-match" title="How well the reranker thinks this passage answers the question">
    <span class="meter" aria-hidden="true"><span style="width:${(v * 100).toFixed(0)}%"></span></span>${s.match < 0.01 ? 'under 1%' : pct(s.match)} match</span>`;
}

/** One passage card. Used for the answer's passages and for the test results. */
function passageHtml(doc, s, { terms = [], reranked = false } = {}) {
  const sents = doc.sentences[s.n - 1] || [];
  const text = sents.map((t, i) => `<span class="sent" data-i="${i}">${highlightTerms(esc(t), terms)}</span>`).join(' ');
  return `
    <li class="passage" id="p-${esc(doc.id)}-${s.n}" data-n="${s.n}" data-doc="${esc(doc.id)}" tabindex="-1" style="--fam:${famVar(s.family)}">
      <div class="p-head">
        <span class="p-num" aria-hidden="true">${s.n}</span>
        <span class="p-paper"><span class="visually-hidden">Passage ${s.n}, </span>${esc(s.short)}</span>
        <span class="p-where">${s.year ? `${s.year}, ` : ''}${pageLabel(s)}</span>
      </div>
      <p class="p-title">${esc(s.title)}</p>
      ${reranked ? `<div class="p-stats">${moveHtml(s)}${matchHtml(s)}</div>` : ''}
      <div class="p-text" data-clamped="true">${text}</div>
      <div class="p-actions">
        <button type="button" class="link p-expand" aria-expanded="false">Show more</button>
        <button type="button" class="link p-view" data-act="view-page" data-doc="${esc(doc.id)}" data-n="${s.n}">${ICON.page}View ${pageLabel(s, true)}</button>
        <span class="p-cited"></span>
      </div>
    </li>`;
}

function renderPassages() {
  const r = state.run;
  const doc = docs.get('main');
  const terms = queryTerms(r.question);
  els.passages.innerHTML = r.sources.map((s) => passageHtml(doc, s, { terms, reranked: r.reranked })).join('');
  renderMarginNote();
}

function renderMarginNote() {
  const r = state.run;
  if (!r.sources.length) { els.marginNote.innerHTML = ''; return; }
  const order = r.reranked ? 'Best first, ranked by the reranker' : 'Best first, ranked by search';
  const c = r.coverage;
  els.marginNote.innerHTML = `${esc(order)}${c ? `<span class="cover-badge" data-level="${c.level}">${esc(COVER[c.level])}</span>` : ''}`;
}

function citeCounts(text) {
  const counts = {};
  (String(text).match(CITE_RE) || []).forEach((m) => {
    m.slice(1, -1).split(',').forEach((x) => { const n = +x.trim(); counts[n] = (counts[n] || 0) + 1; });
  });
  return counts;
}

function uncitedLabel() {
  const n = $$('.passage.uncited', els.passages).length;
  return `Show ${plural(n, 'passage')} that ${n === 1 ? "wasn't" : "weren't"} cited`;
}

function markCitedPassages() {
  const r = state.run;
  const counts = citeCounts(r.answer.text);
  $$('.passage', els.passages).forEach((li) => {
    const c = counts[+li.dataset.n] || 0;
    li.classList.toggle('cited', c > 0);
    li.classList.toggle('uncited', c === 0);
    $('.p-cited', li).textContent = c === 0 ? 'Not cited' : c === 1 ? 'Cited once' : `Cited ${c} times`;
  });
  const uncited = $$('.passage.uncited', els.passages).length;
  const anyCited = uncited < r.sources.length;
  els.passages.classList.toggle('has-cites', anyCited);
  els.uncited.hidden = !(anyCited && uncited);
  els.uncited.innerHTML = uncited ? `<button type="button" class="link" data-act="toggle-uncited" aria-expanded="false">${uncitedLabel()}</button>` : '';
}

function expandPassage(b) {
  const text = b.closest('.passage').querySelector('.p-text');
  const open = text.dataset.clamped === 'true';
  text.dataset.clamped = open ? 'false' : 'true';
  b.textContent = open ? 'Show less' : 'Show more';
  b.setAttribute('aria-expanded', String(open));
  requestAnimationFrame(redrawThread);
}

function viewPassage(b) {
  const doc = docs.get(b.dataset.doc);
  const s = doc?.sources[+b.dataset.n - 1];
  if (s) openPaper(s);
}

// ------------------------------------------------------------ streaming
let streamFrame = 0;
let lastStream = 0;
function scheduleStream() {
  if (streamFrame) return;
  streamFrame = requestAnimationFrame(() => {
    streamFrame = 0;
    const now = performance.now();
    if (now - lastStream < 45) { scheduleStream(); return; }
    lastStream = now;
    renderStream();
  });
}

function renderStream() {
  const r = state.run;
  if (!r || r.answer || r.streamClosed) return;
  const { html } = renderMarkdown(r.streamText, { sources: r.sources, doc: 'main' });
  els.prose.className = `prose streaming${r.mode === 'memo' ? ' memo' : ''}`;
  els.prose.innerHTML = html || '<p></p>';
  let last = els.prose.lastElementChild;
  while (last && last.lastElementChild && /^(UL|OL|BLOCKQUOTE|DIV|TABLE|TBODY|TR)$/.test(last.tagName)) last = last.lastElementChild;
  (last || els.prose).insertAdjacentHTML('beforeend', '<span class="caret" aria-hidden="true"></span>');
  if (!els.meta.textContent) els.meta.textContent = `${state.info?.fake ? 'Test mode' : (state.info?.model || 'Gemini')} is writing…`;
}

// ------------------------------------------------------------ the answer
function renderAnswer() {
  const r = state.run;
  const a = r.answer;
  if (streamFrame) { cancelAnimationFrame(streamFrame); streamFrame = 0; }
  const { html, ctx } = renderMarkdown(a.text, { sources: r.sources, doc: 'main' });
  r.ctx = ctx;
  const doc = docs.get('main');
  if (doc) doc.ctx = ctx;
  els.prose.className = `prose${r.mode === 'memo' ? ' memo' : ''}`;
  els.prose.innerHTML = html || '<p class="empty-answer">The model returned an empty answer.</p>';
  renderMeta();
  markCitedPassages();
  renderPrintSources();
  if (r.mode === 'memo') {
    els.actions.innerHTML = '';
    renderReview();
  } else {
    els.actions.innerHTML = `
      <button type="button" class="btn secondary" data-act="copy">Copy with sources</button>
      <button type="button" class="btn secondary" data-act="to-memo">Turn into a triage memo</button>`;
    renderRelated();
  }
  if (r.showDiff) showDiff(true);
}

function renderMeta() {
  const r = state.run;
  const a = r.answer;
  let text;
  if (state.info?.fake) text = 'Test mode: a placeholder quoted from the passages, not written by Gemini.';
  else if (a.cached) text = `Saved answer from ${when(a.saved_at)}, shown instantly with no Gemini request.`;
  else if (a.edited) text = 'Edited by the reviewer. Checked again, with no Gemini request.';
  else text = `Written by ${a.model}${r.writeMs ? ` in ${secs(r.writeMs)}` : ''}. Saved, so asking again is instant.`;
  const parts = [`<span>${esc(text)}</span>`];
  if (a.cached && !state.info?.fake) parts.push('<button type="button" class="link" data-act="regenerate">Write a new one</button>');
  if (r.prevText) {
    const { added, removed } = diffHtml(r.prevText, a.text);
    const what = r.mode === 'memo' ? (a.edited ? 'your edits' : `draft ${r.memo.revision}`) : 'the first answer';
    parts.push(`<span class="diff-sum">${added} words added and ${removed} removed since ${esc(what)}.</span>
      <button type="button" class="link" data-act="toggle-diff" aria-pressed="${r.showDiff}">${r.showDiff ? 'Hide changes' : 'Show changes'}</button>`);
  }
  els.meta.innerHTML = parts.join(' ');
}

function showDiff(on) {
  const r = state.run;
  r.showDiff = on;
  if (on) {
    const { html } = diffHtml(r.prevText, r.answer.text);
    els.prose.className = `prose diff-view${r.mode === 'memo' ? ' memo' : ''}`;
    els.prose.innerHTML = `<p class="diff-key"><ins>Added</ins> <del>Removed</del></p><div class="diff">${html}</div>`;
  } else {
    const { html, ctx } = renderMarkdown(r.answer.text, { sources: r.sources, doc: 'main' });
    r.ctx = ctx; docs.get('main').ctx = ctx;
    els.prose.className = `prose${r.mode === 'memo' ? ' memo' : ''}`;
    els.prose.innerHTML = html;
    applyFlags();
  }
  const b = $('[data-act="toggle-diff"]', els.meta);
  if (b) { b.textContent = on ? 'Hide changes' : 'Show changes'; b.setAttribute('aria-pressed', String(on)); }
}

function renderGate() {
  const r = state.run;
  const scoped = r.papers.length > 0;
  skipSteps(['write', 'check'], 'Not needed');
  els.prose.className = 'prose';
  els.prose.innerHTML = `
    <div class="gate">
      <p class="gate-title">Not in ${scoped ? 'the selected papers' : 'these papers'}</p>
      <p>${esc(r.gate.message)}</p>
      <p class="gate-note">The closest passages are listed alongside, so you can check for yourself.</p>
      <div class="gate-actions">
        <button type="button" class="btn secondary" data-act="force">Ask Gemini anyway</button>
        ${scoped ? '<button type="button" class="btn secondary" data-act="search-all">Search all papers</button>' : ''}
      </div>
    </div>`;
  els.meta.textContent = 'No Gemini request was made.';
  $$('.passage', els.passages).forEach((li) => li.classList.add('weak'));
  announce('The papers don\'t seem to cover this question. No Gemini request was made.');
}

function renderError(ev) {
  const r = state.run;
  r.streamClosed = true;
  if (streamFrame) { cancelAnimationFrame(streamFrame); streamFrame = 0; }
  const actions = [];
  if (ev.kind === 'overloaded' || ev.kind === 'blank' || (ev.kind === 'other' && ev.step === 'write')) actions.push({ act: 'retry', label: 'Try again' });
  if ((ev.kind === 'quota' || ev.kind === 'overloaded' || ev.kind === 'key') && r.mode !== 'search') actions.push({ act: 'passages', label: 'Use Passages only' });
  const buttons = actions.map((a) => `<button type="button" class="btn small secondary" data-act="${a.act}">${esc(a.label)}</button>`).join('');
  if (r.mode !== 'search' && !r.answer && (r.sources.length || ev.step === 'write')) {
    const title = r.streamText ? 'The answer was cut off, so it isn\'t shown.' : 'No written answer this time.';
    els.prose.className = `prose${r.mode === 'memo' ? ' memo' : ''}`;
    els.prose.innerHTML = `<div class="sheet-error" role="alert"><strong>${esc(title)}</strong>${esc(ev.message)}
      ${r.sources.length ? ' The passages that would have been used are listed alongside.' : ''}
      ${buttons ? `<div class="gate-actions">${buttons}</div>` : ''}</div>`;
    els.meta.textContent = '';
  } else {
    showBanner(ev.message, 'warn', actions);
    if (r.mode !== 'search' && !r.answer) {
      els.prose.className = 'prose';
      els.prose.innerHTML = '<p class="empty-answer">No answer this time.</p>';
    }
  }
  if (!r.sources.length) {
    els.passages.innerHTML = '';
    els.marginNote.textContent = '';
  }
}

function renderRelated() {
  const r = state.run;
  const cited = [...new Set(Object.keys(citeCounts(r.answer.text)).map((n) => r.sources[+n - 1]?.paper_id).filter(Boolean))];
  if (!cited.length || !state.info.related) { els.related.hidden = true; return; }
  const q = norm(r.question);
  const picks = state.info.related.filter((x) => cited.includes(x.paper_id) && norm(x.question) !== q).slice(0, 3);
  if (!picks.length) { els.related.hidden = true; return; }
  const names = cited.map((id) => state.info.papers.find((p) => p.id === id)?.short).filter(Boolean);
  els.related.innerHTML = `
    <h3 id="relatedTitle">More about ${esc(listNames(names.slice(0, 2)))} from our test questions</h3>
    <ul class="related-list">${picks.map((x) => `<li><button type="button" class="link related-q" data-act="ask-related" data-q="${esc(x.question)}">${esc(x.question)}</button></li>`).join('')}</ul>`;
  els.related.hidden = false;
}

function renderPrintSources() {
  const r = state.run;
  els.printSources.innerHTML = `<h3>Sources</h3><ol>${r.sources.map((s) => `<li>${esc(s.title)} (arXiv ${esc(s.paper_id)}), ${esc(pageLabel(s))}. ${esc(s.pdf)}</li>`).join('')}</ol>`;
}

// ------------------------------------------------------------ citation check
function flagReasons(s) {
  const reasons = [];
  if (s.invented && s.invented.length) reasons.push(`It cites passage ${s.invented.join(' and ')}, which doesn't exist.`);
  if (!s.cites.length) reasons.push("This sentence doesn't cite a passage.");
  else if (!s.supported) reasons.push(`Only ${Math.round(s.support * 100)}% of its key words appear in passage ${s.cites.join(' and ')}.`);
  if (s.numbers_missing && s.numbers_missing.length) reasons.push(`${s.numbers_missing.join(', ')} ${s.numbers_missing.length === 1 ? "doesn't" : "don't"} appear in any passage.`);
  return reasons;
}

function flagged(checks) {
  return checks ? checks.sentences.filter((s) => s.kind === 'claim' && flagReasons(s).length) : [];
}

function renderChecks() {
  const r = state.run;
  const c = r.checks;
  if (!c) return;
  const li = (ok, text) => `<li class="${ok ? 'ok' : 'warn'}">${ok ? ICON.ok : ICON.warn}<span>${text}</span></li>`;
  const items = [];
  let verdict;
  if (r.mode === 'memo' && c.memo) {
    const m = c.memo;
    const missing = m.sections.filter((s) => !s.present).map((s) => s.name);
    const bare = m.sections.filter((s) => s.present && !s.cited && !s.not_covered).map((s) => s.name);
    items.push(li(m.all_present, m.all_present ? `All ${m.sections.length} sections present` : `Missing: ${esc(missing.join(', '))}`));
    items.push(li(!c.invented.length, c.invented.length ? `Cites passages that don't exist: ${esc(c.invented.join(', '))}` : 'Every citation points at a retrieved passage'));
    items.push(li(!bare.length, bare.length ? `Not cited or marked "not covered": ${esc(bare.join(', '))}` : 'Every section is cited or marked "Not covered"'));
  }
  if (c.claims === 0) {
    verdict = c.said_no_info
      ? 'The model said these passages don\'t answer the question. Read them yourself, or search all papers.'
      : 'There were no sentences to check.';
  } else {
    const uncited = c.claims - c.cited;
    const unsupported = c.claims - c.supported;
    const issues = flagged(c).length;
    verdict = issues === 0
      ? 'Every sentence cites a passage, and its key words appear there.'
      : `${plural(issues, 'sentence')} worth checking. ${issues === 1 ? 'It has' : 'They have'} a red underline.`;
    if (r.mode !== 'memo') items.push(li(uncited === 0, uncited === 0 ? 'Every sentence cites a passage' : `${plural(uncited, 'sentence')} without a citation`));
    items.push(li(unsupported === 0, unsupported === 0
      ? (c.claims === 1 ? 'The sentence matches the passage it cites' : `All ${c.claims} sentences match the passages they cite`)
      : `${c.supported} of ${c.claims} sentences match the passages they cite`));
    if (c.numbers_missing.length) items.push(li(false, `Not found in any passage: ${esc(c.numbers_missing.join(', '))}`));
    if (c.invented.length && r.mode !== 'memo') items.push(li(false, `Cites passages that don't exist: ${esc(c.invented.join(', '))}`));
  }
  const issues = flagged(c).length;
  const fix = issues ? `<button type="button" class="btn secondary fix" data-act="fix">Fix ${issues === 1 ? 'the flagged sentence' : `the ${issues} flagged sentences`}</button>
      <span class="fix-note">${state.info?.fake ? 'Test mode: no Gemini request.' : `Sends ${issues === 1 ? 'it' : 'them'} back to Gemini with the reasons. One request.`}</span>` : '';
  els.check.innerHTML = `
    <h3 id="checkTitle">${r.mode === 'memo' ? 'Automatic checks' : 'Citation check'}</h3>
    <p class="check-verdict">${esc(verdict)}</p>
    ${items.length ? `<ul class="check-list">${items.join('')}</ul>` : ''}
    ${fix ? `<div class="fix-row">${fix}</div>` : ''}
    <p class="check-note">The sentence check compares the words of each sentence with the passage it cites, so a flag means "look here," not "wrong."</p>`;
  els.check.hidden = false;
  if (r.mode === 'memo') renderReview();
}

function applyFlags() {
  const r = state.run;
  const c = r.checks;
  if (!c || r.showDiff) return;
  const ctxNorm = r.ctx.map(norm);
  const spans = $$('.as', els.prose);
  c.sentences.forEach((s) => {
    if (s.kind !== 'claim') return;
    const reasons = flagReasons(s);
    if (!reasons.length) return;
    const target = norm(s.text);
    if (!target) return;
    let idx = ctxNorm.findIndex((t) => t === target);
    if (idx < 0) idx = ctxNorm.findIndex((t) => t && (t.includes(target) || (t.length > 24 && target.includes(t))));
    const span = spans.find((sp) => +sp.dataset.ctx === idx);
    if (!span || span.classList.contains('flagged')) return;
    span.classList.add('flagged');
    span.insertAdjacentHTML('afterend',
      `<button type="button" class="pen" data-reasons="${esc(JSON.stringify(reasons))}" aria-label="Why this sentence is flagged">?</button>`);
  });
}

function fixNotes() {
  const list = flagged(state.run.checks).map((s, i) => `${i + 1}. "${s.text}" ${flagReasons(s).join(' ')}`);
  return `The citation check flagged these sentences:\n${list.join('\n')}\nRewrite or remove each one so every sentence is supported by the passage it cites.`;
}

// ------------------------------------------------------------ evidence: threads, popover, passages
function bestEvidence(doc, n, contextText) {
  const sents = doc.sentences[n - 1] || [];
  const words = contentWords(contextText);
  let best = 0;
  let bestScore = -1;
  sents.forEach((s, i) => {
    const w = contentWords(s);
    let hits = 0;
    w.forEach((x) => { if (words.has(x)) hits += 1; });
    const score = hits / Math.sqrt(w.size + 2);
    if (score > bestScore) { bestScore = score; best = i; }
  });
  return best;
}

function chipDoc(chip) { return docs.get(chip.dataset.doc || 'main'); }

function evidenceFor(chip) {
  const doc = chipDoc(chip);
  return doc ? bestEvidence(doc, +chip.dataset.n, doc.ctx[+chip.dataset.ctx] || '') : 0;
}

function clearEvidence() {
  $$('.sent.lit').forEach((s) => s.classList.remove('lit'));
  $$('.passage.focus').forEach((p) => p.classList.remove('focus'));
  $$('.cite.active').forEach((c) => c.classList.remove('active'));
  $$('.as.claim').forEach((c) => c.classList.remove('claim'));
}

function lightEvidence(doc, n, ei) {
  clearEvidence();
  const li = document.getElementById(`p-${doc.id}-${n}`);
  if (!li) return null;
  li.classList.add('focus');
  if (li.classList.contains('uncited') && !els.passages.classList.contains('show-uncited') && doc.id === 'main') return null;
  const sent = $(`.sent[data-i="${ei}"]`, li);
  if (sent) {
    const text = $('.p-text', li);
    if (text.dataset.clamped === 'true' && sent.offsetTop + sent.offsetHeight > text.offsetTop + text.clientHeight + 2) {
      text.dataset.clamped = 'false';
      const b = $('.p-expand', li); b.textContent = 'Show less'; b.setAttribute('aria-expanded', 'true');
    }
    sent.classList.add('lit');
  }
  return sent || li;
}

function hoverChip(chip) {
  clearTimeout(state.hideTimer);
  if (chip.classList.contains('pen')) { openPopoverFor(chip); return; }
  const doc = chipDoc(chip);
  if (!doc || els.prose.classList.contains('streaming')) return;
  const n = +chip.dataset.n;
  const ei = evidenceFor(chip);
  const sideBySide = doc.id === 'main' && wide() && !els.grid.classList.contains('search-only');
  if (sideBySide) {
    hidePopover(false);
    const target = lightEvidence(doc, n, ei);
    chip.classList.add('active');
    chip.closest('.as')?.classList.add('claim');
    if (target) showThread(chip, target, els.margin);
  } else {
    openPopoverFor(chip);
  }
}

function leaveChip() {
  clearTimeout(state.leaveTimer);
  state.leaveTimer = setTimeout(() => {
    hideThread();
    if (els.popover.hidden && state.run) {
      const pin = state.run.pinned;
      if (pin) lightEvidence(docs.get('main'), pin.n, pin.ei); else clearEvidence();
    }
    scheduleHide();
  }, 120);
}

function openChip(chip) {
  const doc = chipDoc(chip);
  const s = doc?.sources[+chip.dataset.n - 1];
  if (!s) return;
  hidePopover(false);
  hideThread();
  const ei = evidenceFor(chip);
  openPaper(s, (doc.sentences[s.n - 1] || [])[ei] || '');
}

function goToPassage(doc, n, ei) {
  if (!doc) return;
  if (doc.id === 'main' && !els.passages.classList.contains('show-uncited') && $(`#p-main-${n}`)?.classList.contains('uncited')) {
    els.passages.classList.add('show-uncited');
  }
  const target = lightEvidence(doc, n, ei);
  const li = document.getElementById(`p-${doc.id}-${n}`);
  if (!li) return;
  li.classList.remove('flash'); void li.offsetWidth; li.classList.add('flash');
  (target || li).scrollIntoView({ block: 'center', behavior: reducedMotion() ? 'auto' : 'smooth' });
  li.focus({ preventScroll: true });
  if (doc.id === 'main') state.run.pinned = { n, ei };
}

function openPopoverFor(chip) {
  clearTimeout(state.hideTimer);
  if (chip.classList.contains('pen')) {
    let reasons = [];
    try { reasons = JSON.parse(chip.dataset.reasons); } catch (e) { /* keep empty */ }
    els.popover.innerHTML = `
      <div class="pop-head"><strong>Worth checking</strong></div>
      <ul class="pop-list">${reasons.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>
      <p class="pop-note">An automatic word-overlap check. Read the cited passage to decide.</p>`;
    place(chip);
    return;
  }
  const doc = chipDoc(chip);
  const n = +chip.dataset.n;
  const s = doc?.sources[n - 1];
  if (!s) return;
  const ei = evidenceFor(chip);
  const quote = (doc.sentences[n - 1] || [])[ei] || '';
  $$('.cite.active').forEach((c) => c.classList.remove('active'));
  chip.classList.add('active');
  els.popover.innerHTML = `
    <div class="pop-head"><span class="p-num" style="--fam:${famVar(s.family)}">${n}</span><strong>${esc(s.short)}</strong><span class="pop-where">${s.year ? `${s.year}, ` : ''}${esc(pageLabel(s))}</span></div>
    <p class="pop-label">The sentence in the passage that best matches the claim</p>
    <blockquote class="pop-quote"><mark>${esc(quote.length > 420 ? `${quote.slice(0, 420)}…` : quote)}</mark></blockquote>
    <div class="pop-actions">
      <button type="button" class="btn small" data-act="view-page" data-doc="${esc(doc.id)}" data-n="${n}" data-ei="${ei}">${ICON.page}View ${esc(pageLabel(s, true))}</button>
      ${document.getElementById(`p-${doc.id}-${n}`) ? `<button type="button" class="link" data-act="goto" data-doc="${esc(doc.id)}" data-n="${n}" data-ei="${ei}">Show the passage</button>` : ''}
    </div>`;
  const view = $('[data-act="view-page"]', els.popover);
  view.addEventListener('click', (e) => { e.stopPropagation(); hidePopover(false); openPaper(s, quote); }, { once: true });
  place(chip);
  if (doc.id === 'main') lightEvidence(doc, n, ei);
  chip.classList.add('active');
}

function place(anchor) {
  const pop = els.popover;
  pop.hidden = false;
  if (window.innerWidth < 720) { pop.classList.add('sheet-mode'); pop.style.left = ''; pop.style.top = ''; return; }
  pop.classList.remove('sheet-mode');
  const a = anchor.getBoundingClientRect();
  const w = pop.offsetWidth;
  const h = pop.offsetHeight;
  const left = Math.min(Math.max(12, a.left + a.width / 2 - w / 2), window.innerWidth - w - 12);
  let top = a.bottom + 8;
  if (top + h > window.innerHeight - 12) top = Math.max(12, a.top - h - 8);
  pop.style.left = `${left}px`;
  pop.style.top = `${top}px`;
}

function scheduleHide() {
  clearTimeout(state.hideTimer);
  state.hideTimer = setTimeout(() => hidePopover(), 260);
}

function hidePopover(restore = true) {
  clearTimeout(state.hideTimer);
  if (els.popover.hidden) return;
  els.popover.hidden = true;
  if (restore && state.run) {
    const pin = state.run.pinned;
    if (pin && docs.get('main')) lightEvidence(docs.get('main'), pin.n, pin.ei); else clearEvidence();
  }
}

// ------------------------------------------------------------ memo review
function renderReview() {
  const r = state.run;
  if (r.mode !== 'memo' || !r.answer) return;
  const m = r.memo;
  const approved = r.approved;
  if (r.editing) return;
  const help = approved
    ? `Approved${approved.by ? ` by ${approved.by}` : ''} and downloaded. Download it again, print it, or ask for more changes.`
    : 'Read the memo against its passages. Edit it yourself, send it back with notes, or approve it.';
  const drafts = m.drafts.length > 1
    ? `<details class="history"><summary>History (${plural(m.drafts.length, 'version')})</summary><ol>${m.drafts.map((d) => `<li><strong>${esc(d.label)}</strong>${d.note ? `, after the note "${esc(d.note)}"` : ''}</li>`).join('')}</ol></details>`
    : '';
  els.review.innerHTML = `
    <h3 id="reviewTitle">Review</h3>
    <p class="review-help">${esc(help)}</p>
    <div class="review-tools">
      <button type="button" class="btn secondary" data-act="edit">Edit the text</button>
      <button type="button" class="btn secondary" data-act="copy">Copy with sources</button>
      ${approved ? '<button type="button" class="btn secondary" data-act="print">Print or save as PDF</button>' : ''}
    </div>
    <label class="field-label" for="notes">Notes for the next draft</label>
    <textarea id="notes" rows="3" placeholder="For example: add the memory savings numbers, and say which hardware was tested."></textarea>
    <div class="review-row">
      <button type="button" class="btn secondary" data-act="revise">Revise with notes</button>
      <span class="spacer"></span>
      <label class="visually-hidden" for="approver">Your name</label>
      <input id="approver" class="approver" type="text" placeholder="Your name" autocomplete="name" value="${esc(store.get('zayi.approver', ''))}">
      <button type="button" class="btn approve" data-act="approve">${approved ? 'Download again' : 'Approve and download'}</button>
    </div>
    ${drafts}`;
  els.review.hidden = false;
}

function startEditing() {
  const r = state.run;
  r.editing = true;
  if (r.showDiff) r.showDiff = false;
  hidePopover(false);
  els.prose.className = 'prose editing';
  els.prose.innerHTML = `
    <label class="field-label" for="editor">The memo, in Markdown. Keep the [n] citations.</label>
    <textarea id="editor" class="editor" spellcheck="true">${esc(r.answer.text)}</textarea>
    <div class="edit-row">
      <button type="button" class="btn primary" data-act="save-edit">Save and check again</button>
      <button type="button" class="btn secondary" data-act="cancel-edit">Cancel</button>
    </div>`;
  els.review.hidden = true;
  const ed = $('#editor');
  ed.style.height = `${Math.min(Math.max(ed.scrollHeight + 4, 320), 900)}px`;
  ed.focus();
}

async function saveEdit() {
  const r = state.run;
  const text = $('#editor').value.trim();
  if (!text) return;
  r.editing = false;
  if (text === r.answer.text.trim()) { renderAnswer(); renderChecks(); applyFlags(); return; }
  let checks;
  try {
    const res = await fetch('/api/check', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, mode: r.mode, sources: r.sources.map((s) => ({ text: s.text })) }),
    });
    checks = await res.json();
  } catch (err) {
    showBanner('Couldn\'t check the edited text. Is python app.py still running?');
    r.editing = true;
    return;
  }
  r.prevText = r.answer.text;
  r.answer = { ...r.answer, text, edited: true, cached: false };
  r.memo.drafts.push({ text, label: 'Edited by the reviewer', at: Date.now() });
  r.approved = null;
  els.stamp.hidden = true;
  r.checks = checks;
  renderAnswer();
  renderChecks();
  applyFlags();
  announce('Edits saved and checked again.');
}

function sourcesMarkdown() {
  return state.run.sources.map((s) => `[${s.n}] ${s.title} (arXiv ${s.paper_id}), ${pageLabel(s)}. ${s.pdf}`).join('\n');
}

function copyText() {
  const r = state.run;
  const head = r.mode === 'memo' ? `# Triage memo: ${r.question}` : `**${r.question}**`;
  return `${head}\n\n${r.answer.text.trim()}\n\nSources\n${sourcesMarkdown()}\n`;
}

function downloadMemo() {
  const r = state.run;
  const a = r.approved;
  const date = new Date(a.at).toLocaleString('en-US', { year: 'numeric', month: 'long', day: 'numeric', hour: 'numeric', minute: '2-digit' });
  const c = r.checks;
  const checks = c ? [
    c.memo ? `- Sections: ${c.memo.all_present ? 'all present' : 'some missing'}; every section cited or marked "Not covered": ${c.memo.all_cited_or_marked ? 'yes' : 'no'}` : null,
    `- Sentences that match the passage they cite: ${c.supported} of ${c.claims}`,
    c.invented.length ? `- Cites passages that don't exist: ${c.invented.join(', ')}` : '- Every citation points at a retrieved passage',
  ].filter(Boolean).join('\n') : '';
  const notes = r.memo.notes.length ? `\n\n## Reviewer notes\n\n${r.memo.notes.map((x, i) => `${i + 1}. ${x}`).join('\n')}` : '';
  const text = `# Triage memo: ${r.question}

Approved by ${a.by || 'the reviewer'} on ${date}. Drafted with Zayi Research Desk (${r.answer.model || state.info.model}) from ${plural(r.sources.length, 'passage')}, ${plural(r.memo.drafts.length, 'version')}.

${r.answer.text.trim()}

## Sources

${sourcesMarkdown()}

## Automatic checks at approval

${checks}${notes}
`;
  download(`zayi-memo-${slug(r.question)}.md`, text);
}

// ------------------------------------------------------------ actions
function onAction(e) {
  const b = e.target.closest('[data-act]');
  if (!b || b.dataset.act === 'view-page' || b.dataset.act === 'goto' || b.dataset.act === 'toggle-uncited') return;
  const r = state.run;
  switch (b.dataset.act) {
    case 'copy':
      copyToClipboard(copyText(), b);
      break;
    case 'to-memo':
      setMode('memo');
      ask({ question: r.question, mode: 'memo', reuse: true });
      break;
    case 'regenerate':
      ask({ question: r.question, mode: r.mode, reuse: true, fresh: true });
      break;
    case 'retry':
      ask({ question: r.question, mode: r.mode, reuse: true, force: r.force, notes: r.notes, draft: r.draft, keepMemo: true, prevText: r.prevText });
      break;
    case 'force':
      ask({ question: r.question, mode: r.mode, reuse: true, force: true });
      break;
    case 'search-all':
      state.selected.clear(); updateScope();
      ask({ question: r.question, mode: r.mode });
      break;
    case 'passages':
      setMode('search');
      ask({ question: r.question, mode: 'search', reuse: true });
      break;
    case 'ask-related':
      els.q.value = b.dataset.q; autosize();
      setMode('answer');
      ask({ question: b.dataset.q, mode: 'answer' });
      break;
    case 'toggle-diff':
      showDiff(!r.showDiff);
      break;
    case 'fix': {
      const notes = fixNotes();
      if (r.mode === 'memo') {
        r.memo.notes.push('Fix the sentences the citation check flagged.');
        r.memo.pendingNote = 'fix the flagged sentences';
        r.memo.revision += 1;
      }
      ask({ question: r.question, mode: r.mode, reuse: true, notes, draft: r.answer.text, keepMemo: true, prevText: r.answer.text, revisionKind: 'fix' });
      break;
    }
    case 'revise': {
      const field = $('#notes', els.review);
      const notes = field.value.trim();
      if (!notes) { field.focus(); $('.review-help', els.review).textContent = 'Write what should change first.'; return; }
      r.memo.notes.push(notes);
      r.memo.pendingNote = notes;
      r.memo.revision += 1;
      ask({ question: r.question, mode: 'memo', reuse: true, notes, draft: r.answer.text, keepMemo: true, prevText: r.answer.text });
      break;
    }
    case 'edit':
      startEditing();
      break;
    case 'save-edit':
      saveEdit();
      break;
    case 'cancel-edit':
      r.editing = false;
      renderAnswer(); renderChecks(); applyFlags();
      break;
    case 'print':
      window.print();
      break;
    case 'approve': {
      const by = $('#approver', els.review).value.trim();
      store.set('zayi.approver', by);
      if (!r.approved) r.approved = { by, at: Date.now() };
      else r.approved.by = by || r.approved.by;
      const date = new Date(r.approved.at).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
      els.stamp.textContent = `Approved${r.approved.by ? ` by ${r.approved.by}` : ''}, ${date}`;
      els.stamp.hidden = false;
      els.stamp.classList.remove('press'); void els.stamp.offsetWidth; els.stamp.classList.add('press');
      downloadMemo();
      renderReview();
      announce('Memo approved and downloaded.');
      break;
    }
    default:
      break;
  }
}

// ------------------------------------------------------------ banner
function showBanner(message, tone = 'warn', actions = []) {
  els.banner.dataset.tone = tone;
  els.banner.innerHTML = `<p>${esc(message)}</p>${actions.map((a) => `<button type="button" class="btn small secondary" data-act="${a.act}">${esc(a.label)}</button>`).join('')}`;
  els.banner.hidden = false;
}
function hideBanner() { els.banner.hidden = true; els.banner.innerHTML = ''; }

init();
