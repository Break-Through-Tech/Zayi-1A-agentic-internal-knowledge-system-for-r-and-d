/* Zayi Research Desk: the page.
   Talks to app.py: GET /api/info, GET /api/status, POST /api/ask (a stream of events). */
(() => {
  'use strict';

  // ------------------------------------------------------------ helpers
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmt = (n) => Number(n || 0).toLocaleString('en-US');
  const secs = (ms) => (ms < 1000 ? `${Math.max(Math.round(ms), 1)} ms` : `${(ms / 1000).toFixed(1)} s`);
  const plural = (n, word, many = `${word}s`) => `${n} ${n === 1 ? word : many}`;
  const ordinal = (n) => {
    const s = n % 100 >= 11 && n % 100 <= 13 ? 'th' : ({ 1: 'st', 2: 'nd', 3: 'rd' }[n % 10] || 'th');
    return `${n}${s}`;
  };
  const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const store = {
    get(key, fallback) {
      try { const v = localStorage.getItem(key); return v === null ? fallback : JSON.parse(v); } catch (e) { return fallback; }
    },
    set(key, value) {
      try { localStorage.setItem(key, JSON.stringify(value)); } catch (e) { /* private mode: keep going */ }
    },
  };

  // Same stopwords as eval/answer_checks.py, so "which sentence is the evidence" matches the check.
  const STOP = new Set(`a about above after again all also am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further had has have having
    he her here hers him his how i if in into is it its just may me might more most my no nor not of off on once only
    or other our out over own same she should so some such than that the their them then there these they this those
    through to too under until up us very was we were what when where which while who whom why will with would you
    your paper papers model models method approach`.split(/\s+/));
  const CITE_RE = /\[(\d+(?:\s*,\s*\d+)*)\]/g;
  const stripCites = (s) => s.replace(CITE_RE, ' ');
  const stem = (t) => (t.length > 3 && t.endsWith('s') && !t.endsWith('ss') ? t.slice(0, -1) : t);
  const contentWords = (text) => new Set(
    (stripCites(String(text)).toLowerCase().match(/[a-z0-9]+/g) || [])
      .filter((t) => !STOP.has(t) && (t.length > 2 || /^\d+$/.test(t)))
      .map(stem),
  );
  const norm = (s) => stripCites(String(s)).toLowerCase().replace(/[^a-z0-9%]+/g, ' ').trim();

  const FAMILY = { 'RAG methods': 1, Retrieval: 2, Agents: 3, 'Long context': 4, Evaluation: 5, Efficiency: 6 };
  const famVar = (family) => `var(--fam-${FAMILY[family] || 0})`;
  const MODE = {
    answer: { hint: 'A short answer with a citation after every claim.', button: 'Ask', kind: 'Answer' },
    memo: { hint: 'A triage memo you can review, ask to revise, and approve.', button: 'Draft memo', kind: 'Triage memo' },
    search: { hint: 'The best-matching passages, ranked. Makes no Gemini request.', button: 'Find passages', kind: 'Passages' },
  };
  const ICON = {
    ok: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8.5l3 3 7-7"/></svg>',
    warn: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 3.5v5.5M8 12.2v.3"/></svg>',
    up: '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M6 10V2.5M2.8 5.5 6 2.3l3.2 3.2"/></svg>',
    down: '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M6 2v7.5M2.8 6.5 6 9.7l3.2-3.2"/></svg>',
    same: '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2 6h8"/></svg>',
  };

  // ------------------------------------------------------------ elements
  const els = {
    form: $('#askForm'), q: $('#question'), ask: $('#askBtn'), hint: $('#modeHint'),
    modes: $$('.mode'), scopeBtn: $('#scopeBtn'), scopeLabel: $('#scopeLabel'), k: $('#kSelect'), rerank: $('#rerank'),
    library: $('#library'), libraryNote: $('#libraryNote'), paperIndex: $('#paperIndex'), clearScope: $('#clearScope'),
    intro: $('#intro'), lede: $('#lede'), examples: $('#examples'), exampleList: $('#exampleList'),
    results: $('#results'), trace: $('#trace'), grid: $('#resultsGrid'), banner: $('#banner'),
    sheet: $('#sheet'), kind: $('#sheetKind'), question: $('#sheetQuestion'), meta: $('#sheetMeta'),
    prose: $('#prose'), actions: $('#sheetActions'), check: $('#check'), review: $('#review'), stamp: $('#stamp'),
    marginNote: $('#marginNote'), passages: $('#passages'),
    popover: $('#popover'), live: $('#live'), status: $('#status'),
    historyBtn: $('#historyBtn'), historyMenu: $('#historyMenu'), themeBtn: $('#themeBtn'), foot: $('#foot'),
  };

  const state = {
    info: null,
    mode: 'answer',
    selected: new Set(),
    controller: null,
    run: null,
    hideTimer: null,
  };

  // ------------------------------------------------------------ start up
  async function init() {
    applyTheme(store.get('zayi.theme', null));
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
    els.lede.textContent = `Answers and triage memos built only from ${n} machine learning papers, with every claim linked to the passage and page it came from.`;
    renderLibrary();
    renderExamples();
    renderFooter();
    updateScope();
    pollStatus();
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
      const b = e.target.closest('.paper'); if (!b) return;
      const id = b.dataset.id;
      if (state.selected.has(id)) state.selected.delete(id); else state.selected.add(id);
      updateScope();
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
        els.q.value = item.dataset.q; autosize(); setMode(item.dataset.mode || 'answer');
        closeHistory(); els.q.focus();
      } else if (e.target.closest('[data-act="clear-history"]')) {
        store.set('zayi.history', []); closeHistory();
      }
    });

    // citations, flags, passages
    els.prose.addEventListener('mouseover', (e) => {
      const chip = e.target.closest('.cite:not(.invalid), .pen');
      if (chip) openPopoverFor(chip);
    });
    els.prose.addEventListener('focusin', (e) => {
      const chip = e.target.closest('.cite:not(.invalid), .pen');
      if (chip) openPopoverFor(chip);
    });
    els.prose.addEventListener('mouseout', (e) => {
      if (e.target.closest('.cite, .pen')) scheduleHide();
    });
    els.prose.addEventListener('click', (e) => {
      const chip = e.target.closest('.cite:not(.invalid)');
      if (chip) { const ei = evidenceFor(chip); hidePopover(false); goToPassage(+chip.dataset.n, ei); return; }
      const pen = e.target.closest('.pen');
      if (pen) openPopoverFor(pen);
    });
    els.popover.addEventListener('mouseenter', () => clearTimeout(state.hideTimer));
    els.popover.addEventListener('mouseleave', scheduleHide);
    els.popover.addEventListener('click', (e) => {
      const go = e.target.closest('[data-act="goto"]');
      if (go) { goToPassage(+go.dataset.n, +go.dataset.ei); hidePopover(false); }
    });
    els.passages.addEventListener('click', (e) => {
      const b = e.target.closest('.p-expand'); if (!b) return;
      const text = b.closest('.passage').querySelector('.p-text');
      const open = text.dataset.clamped === 'true';
      text.dataset.clamped = open ? 'false' : 'true';
      b.textContent = open ? 'Show less' : 'Show full passage';
      b.setAttribute('aria-expanded', String(open));
    });
    els.actions.addEventListener('click', onAction);
    els.meta.addEventListener('click', onAction);
    els.banner.addEventListener('click', onAction);
    els.review.addEventListener('click', onAction);
    els.check.addEventListener('click', onAction);

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') { hidePopover(); closeHistory(); }
      const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || '');
      if (e.key === '/' && !typing) { e.preventDefault(); els.q.focus(); }
    });
    document.addEventListener('click', (e) => {
      if (!e.target.closest('.menu-wrap')) closeHistory();
      if (!e.target.closest('.popover, .cite, .pen')) hidePopover();
    });
    window.addEventListener('resize', () => hidePopover());
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener?.('change', () => applyTheme(store.get('zayi.theme', null)));
  }

  function autosize() {
    els.q.style.height = 'auto';
    els.q.style.height = `${Math.min(els.q.scrollHeight + 2, 220)}px`;
  }

  // ------------------------------------------------------------ theme, status, footer
  function isDark() {
    const t = document.documentElement.dataset.theme;
    return t ? t === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches;
  }
  function applyTheme(theme) {
    if (theme) document.documentElement.dataset.theme = theme; else delete document.documentElement.dataset.theme;
    const dark = isDark();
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

  function renderFooter() {
    const i = state.info;
    els.foot.innerHTML = `<p>Search runs on this computer with ${esc(i.embedder)} and the ${esc(i.reranker)} reranker, so it uses no quota.
      Answers and memos are written by ${esc(i.model)}. ${i.papers.length} papers, ${fmt(i.pages)} pages, ${fmt(i.passages)} passages.
      Built by Zayi 1A for Break Through Tech AI Studio.</p>`;
  }

  // ------------------------------------------------------------ modes, scope, library, examples, history
  function setMode(mode) {
    state.mode = mode;
    els.modes.forEach((b) => {
      const on = b.dataset.mode === mode;
      b.setAttribute('aria-checked', String(on)); b.tabIndex = on ? 0 : -1;
    });
    els.hint.textContent = MODE[mode].hint;
    if (!state.controller) els.ask.textContent = MODE[mode].button;
  }

  function renderLibrary() {
    els.paperIndex.innerHTML = state.info.papers.map((p) => `
      <li><button type="button" class="paper" data-id="${esc(p.id)}" aria-pressed="false" style="--fam:${famVar(p.family)}">
        <span class="paper-check" aria-hidden="true"></span>
        <span class="paper-name">${esc(p.short)}</span>
        <span class="paper-year">${p.year || ''}</span>
        <span class="paper-title"><span class="paper-family">${esc(p.family)}</span>, ${p.pages} pages. ${esc(p.title)}</span>
      </button></li>`).join('');
  }

  function selectedPapers() {
    return state.info ? state.info.papers.filter((p) => state.selected.has(p.id)) : [];
  }

  function updateScope() {
    if (!state.info) return;
    const total = state.info.papers.length;
    const chosen = selectedPapers();
    if (chosen.length === total) state.selected.clear();
    const n = state.selected.size;
    els.scopeLabel.textContent = n === 0 ? `All ${total} papers` : n === 1 ? chosen[0].short : `${n} papers`;
    els.libraryNote.textContent = n === 0
      ? `Searching all ${total}. Pick papers to narrow the search.`
      : `Searching ${chosen.map((p) => p.short).join(', ')}.`;
    els.clearScope.hidden = n === 0;
    $$('.paper', els.paperIndex).forEach((b) => b.setAttribute('aria-pressed', String(state.selected.has(b.dataset.id))));
  }

  function toggleLibrary(force) {
    const show = force ?? els.library.hidden;
    els.library.hidden = !show;
    els.scopeBtn.setAttribute('aria-expanded', String(show));
  }

  function renderExamples() {
    els.exampleList.innerHTML = state.info.examples.map((x) => `
      <li><button type="button" class="example" data-q="${esc(x.question)}">
        <span class="example-q">${esc(x.question)}</span><span class="example-paper">${esc(x.paper)}</span>
      </button></li>`).join('');
  }

  function rememberQuestion(question, mode) {
    const list = store.get('zayi.history', []).filter((h) => h.q !== question);
    list.unshift({ q: question, mode, at: Date.now() });
    store.set('zayi.history', list.slice(0, 12));
  }

  function toggleHistory() {
    if (!els.historyMenu.hidden) { closeHistory(); return; }
    const list = store.get('zayi.history', []);
    els.historyMenu.innerHTML = list.length
      ? list.map((h) => `<button type="button" class="menu-item" data-q="${esc(h.q)}" data-mode="${esc(h.mode)}">
          <span class="menu-q">${esc(h.q)}</span>
          <span class="menu-sub">${esc(MODE[h.mode]?.kind || 'Answer')}, ${new Date(h.at).toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })}</span>
        </button>`).join('') + '<div class="menu-foot"><button type="button" class="link" data-act="clear-history">Clear recent questions</button></div>'
      : '<p class="menu-empty">Questions you ask will show up here.</p>';
    els.historyMenu.hidden = false;
    els.historyBtn.setAttribute('aria-expanded', 'true');
  }
  function closeHistory() {
    els.historyMenu.hidden = true;
    els.historyBtn.setAttribute('aria-expanded', 'false');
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
    const ctrl = new AbortController();
    state.controller = ctrl;
    const memo = extra.keepMemo && state.run?.memo ? state.run.memo : { revision: 0, notes: [], draft: '' };
    state.run = { ...payload, sources: [], sentences: [], ctx: [], answer: null, checks: null, error: null, memo, approved: null, timers: {} };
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
      if (state.controller !== ctrl) return;  // replaced by a newer question
      if (err.name === 'AbortError') showBanner('Stopped. Ask again whenever you are ready.', 'info');
      else showBanner(`Lost the connection to the app (${err.message}). Check that python app.py is still running, then try again.`);
      if (!state.run.answer && state.run.mode !== 'search') els.prose.innerHTML = '<p class="empty-answer">No answer this time.</p>';
    } finally {
      if (state.controller === ctrl) {
        state.controller = null;
        els.ask.classList.remove('stop'); els.ask.textContent = MODE[state.mode].button;
        settleTrace();
      }
    }
  }

  function showResults(p) {
    document.body.classList.add('results-on');
    els.intro.hidden = true;
    els.examples.hidden = true;
    toggleLibrary(false);
    els.results.hidden = false;
    hideBanner();
    els.grid.classList.toggle('search-only', p.mode === 'search');
    els.kind.textContent = p.mode === 'memo' && p.notes ? `${MODE.memo.kind}, draft ${state.run.memo.revision + 1}` : MODE[p.mode].kind;
    els.question.textContent = p.question;
    els.meta.textContent = '';
    els.prose.className = 'prose';
    els.prose.innerHTML = '<div class="skeleton" aria-hidden="true"><span></span><span></span><span></span></div>';
    els.actions.innerHTML = '';
    els.check.hidden = true; els.check.innerHTML = '';
    els.review.hidden = true; els.review.innerHTML = '';
    els.stamp.hidden = true;
    els.marginNote.textContent = '';
    els.passages.innerHTML = Array.from({ length: Math.min(p.k, 4) }, () => '<li class="skeleton-passage"><div class="skeleton"><span></span><span></span><span></span></div></li>').join('');
    buildTrace(p);
    autosize();
    els.results.scrollIntoView({ block: 'start', behavior: reducedMotion() ? 'auto' : 'smooth' });
  }

  // ------------------------------------------------------------ events from the server
  function onEvent(ev) {
    const r = state.run;
    switch (ev.type) {
      case 'start':
        r.question = ev.question;
        rememberQuestion(ev.question, ev.mode);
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
        r.sentences = ev.sources.map((s) => splitSentences(s.text));
        renderPassages();
        if (r.mode === 'search') announce(`${plural(ev.sources.length, 'passage')} found.`);
        break;
      case 'answer':
        r.answer = ev;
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
    return {
      search: scoped.length === 1 ? `Search ${scoped[0].short} (${fmt(passages)} passages)` : `Search ${fmt(passages)} passages`,
      rerank: `Rerank the top ${pool}`,
      write: p.mode === 'memo' ? (p.notes ? 'Revise the memo' : 'Draft the memo') : 'Write the answer',
      check: 'Check citations',
    }[id];
  }

  function buildTrace(p) {
    const ids = ['search'];
    if (p.rerank) ids.push('rerank');
    if (p.mode !== 'search') ids.push('write', 'check');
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
      if (typeof ev.ms === 'number') time.textContent = secs(ev.ms);
      if (ev.id === 'write') state.run.writeMs = ev.ms;
    }
  }

  function settleTrace() {
    if (!state.run) return;
    Object.values(state.run.timers).forEach(clearInterval);
    $$('.step[data-state="running"]', els.trace).forEach((li) => { li.dataset.state = 'stopped'; });
  }

  // ------------------------------------------------------------ passages
  function splitSentences(text) {
    const flat = String(text).replace(/\s+/g, ' ').trim();
    const parts = flat.split(/(?<=[.!?])\s+(?=[A-Z0-9(“"])/);
    return parts.filter(Boolean);
  }

  function queryTerms(question) {
    return [...contentWords(question)].filter((t) => t.length >= 4 && t !== 'quot');
  }

  function highlightTerms(escaped, terms) {
    if (!terms.length) return escaped;
    const re = new RegExp(`\\b(${terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')})[a-z]*`, 'gi');
    return escaped.replace(re, '<b class="q">$&</b>');
  }

  function pageLabel(s, long = false) {
    if (s.page === s.end_page || !s.end_page) return long ? `page ${s.page}` : `p. ${s.page}`;
    return long ? `page ${s.page}` : `pp. ${s.page}–${s.end_page}`;
  }

  function moveHtml(s) {
    if (s.search_rank > s.n) return `<p class="p-move up">${ICON.up}Up from ${ordinal(s.search_rank)} in search</p>`;
    if (s.search_rank < s.n) return `<p class="p-move">${ICON.down}Down from ${ordinal(s.search_rank)} in search</p>`;
    return `<p class="p-move">${ICON.same}Also ${ordinal(s.n)} in search</p>`;
  }

  function renderPassages() {
    const r = state.run;
    const terms = queryTerms(r.question);
    els.marginNote.textContent = r.reranked ? 'Best first, ranked by the reranker' : 'Best first, ranked by search';
    els.passages.innerHTML = r.sources.map((s) => {
      const text = r.sentences[s.n - 1].map((t, i) => `<span class="sent" data-i="${i}">${highlightTerms(esc(t), terms)}</span>`).join(' ');
      return `
        <li class="passage" id="passage-${s.n}" data-n="${s.n}" tabindex="-1" style="--fam:${famVar(s.family)}">
          <div class="p-head">
            <span class="p-num" aria-hidden="true">${s.n}</span>
            <span class="p-paper"><span class="visually-hidden">Passage ${s.n}, </span>${esc(s.short)}</span>
            <span class="p-where">${s.year ? `${s.year}, ` : ''}${pageLabel(s)}</span>
          </div>
          <p class="p-title">${esc(s.title)}</p>
          ${r.reranked ? moveHtml(s) : ''}
          <div class="p-text" data-clamped="true">${text}</div>
          <div class="p-actions">
            <button type="button" class="link p-expand" aria-expanded="false">Show full passage</button>
            <a class="link" href="${esc(s.pdf)}" target="_blank" rel="noopener">Open PDF at ${pageLabel(s, true)}</a>
            <span class="p-cited"></span>
          </div>
        </li>`;
    }).join('');
  }

  function markCitedPassages() {
    const r = state.run;
    const counts = {};
    (r.answer.text.match(CITE_RE) || []).forEach((m) => {
      m.slice(1, -1).split(',').forEach((x) => { const n = +x.trim(); counts[n] = (counts[n] || 0) + 1; });
    });
    $$('.passage', els.passages).forEach((li) => {
      const n = +li.dataset.n;
      const c = counts[n] || 0;
      li.classList.toggle('cited', c > 0);
      li.classList.toggle('uncited', c === 0);
      $('.p-cited', li).textContent = c === 0 ? 'Not cited' : c === 1 ? 'Cited once' : `Cited ${c} times`;
    });
  }

  // ------------------------------------------------------------ the answer
  // A small Markdown renderer. Everything is escaped first, so model output can't inject HTML.
  function renderMarkdown(md, sources) {
    const ctx = [];
    const out = [];
    let para = [];
    let list = null;
    const flushPara = () => { if (para.length) { out.push(`<p>${inline(para.join(' '))}</p>`); para = []; } };
    const flushList = () => {
      if (list) { out.push(`<${list.type}>${list.items.map((t) => `<li>${inline(t)}</li>`).join('')}</${list.type}>`); list = null; }
    };
    const lines = String(md || '').replace(/\r\n?/g, '\n').split('\n');
    for (let i = 0; i < lines.length; i += 1) {
      const line = lines[i];
      let m;
      if (/^\s*```/.test(line)) {
        flushPara(); flushList();
        const code = [];
        for (i += 1; i < lines.length && !/^\s*```/.test(lines[i]); i += 1) code.push(lines[i]);
        out.push(`<pre><code>${esc(code.join('\n'))}</code></pre>`);
      } else if ((m = line.match(/^\s*(#{1,6})\s+(.*?)\s*#*\s*$/))) {
        flushPara(); flushList();
        const tag = m[1].length <= 2 ? 'h3' : 'h4';
        out.push(`<${tag}>${esc(m[2].replace(/\*\*/g, ''))}</${tag}>`);
      } else if ((m = line.match(/^\s*[-*•]\s+(.*)$/))) {
        flushPara();
        if (!list || list.type !== 'ul') { flushList(); list = { type: 'ul', items: [] }; }
        list.items.push(m[1]);
      } else if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) {
        flushPara();
        if (!list || list.type !== 'ol') { flushList(); list = { type: 'ol', items: [] }; }
        list.items.push(m[1]);
      } else if (!line.trim()) {
        flushPara(); flushList();
      } else if (list && /^\s{2,}\S/.test(line)) {
        list.items[list.items.length - 1] += ` ${line.trim()}`;
      } else {
        flushList(); para.push(line.trim());
      }
    }
    flushPara(); flushList();
    return { html: out.join(''), ctx };

    function inline(text) {
      // Split into sentences, keeping citation groups that follow the full stop with their sentence.
      const segs = text.replace(/([.!?]["”’)]?)((?:\s*\[\d+(?:\s*,\s*\d+)*\])*)\s+(?=[A-Z(“"])/g, '$1$2\u0001').split('\u0001');
      return segs.map((seg) => {
        const id = ctx.push(stripCites(seg).replace(/\*\*/g, '').replace(/\s+/g, ' ').trim()) - 1;
        let h = esc(seg);
        h = h.replace(/`([^`]+)`/g, '<code>$1</code>');
        h = h.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
        h = h.replace(/(^|[\s(])\*([^*\s][^*]*?)\*(?=[\s).,;:!?]|$)/g, '$1<em>$2</em>');
        h = h.replace(CITE_RE, (all, nums) => nums.split(',').map((x) => chip(+x.trim(), id)).join(''));
        return `<span class="as" data-ctx="${id}">${h}</span>`;
      }).join(' ');
    }

    function chip(n, ctxId) {
      const s = sources[n - 1];
      if (!s) return `<span class="cite invalid" title="There is no passage ${n}" data-bad="${n}">${n}</span>`;
      return `<button type="button" class="cite" data-n="${n}" data-ctx="${ctxId}" aria-label="Passage ${n}: ${esc(s.short)}, ${esc(pageLabel(s, true))}">${n}</button>`;
    }
  }

  function renderAnswer() {
    const r = state.run;
    const a = r.answer;
    if (r.mode === 'memo') r.memo.draft = a.text;
    const { html, ctx } = renderMarkdown(a.text, r.sources);
    r.ctx = ctx;
    els.prose.className = `prose${r.mode === 'memo' ? ' memo' : ''}`;
    els.prose.innerHTML = html || '<p class="empty-answer">The model returned an empty answer.</p>';
    if (state.info?.fake) {
      els.meta.textContent = 'Test mode: a placeholder quoted from the passages, not written by Gemini.';
    } else if (a.cached) {
      const when = a.saved_at ? new Date(a.saved_at).toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }) : 'earlier';
      els.meta.innerHTML = `Saved answer from ${esc(when)}, shown instantly with no Gemini request.
        <button type="button" class="link" data-act="regenerate">Write a new one</button>`;
    } else {
      els.meta.textContent = `Written by ${a.model}${r.writeMs ? ` in ${secs(r.writeMs)}` : ''}. Saved, so asking again is instant.`;
    }
    markCitedPassages();
    if (r.mode === 'memo') {
      els.actions.innerHTML = '<button type="button" class="btn secondary" data-act="copy">Copy memo with sources</button>';
      renderReview();
    } else {
      els.actions.innerHTML = `
        <button type="button" class="btn secondary" data-act="copy">Copy with sources</button>
        <button type="button" class="btn secondary" data-act="to-memo">Turn into a triage memo</button>`;
    }
  }

  function renderError(ev) {
    const r = state.run;
    const actions = [];
    if (ev.kind === 'overloaded') actions.push({ act: 'retry', label: 'Try again' });
    if ((ev.kind === 'quota' || ev.kind === 'overloaded' || ev.kind === 'key') && r.mode !== 'search') actions.push({ act: 'passages', label: 'Use Passages only' });
    showBanner(ev.message, 'warn', actions);
    if (r.mode !== 'search' && !r.answer) {
      els.prose.innerHTML = r.sources.length
        ? '<p class="empty-answer">No written answer this time. The passages that would have been used are listed alongside.</p>'
        : '<p class="empty-answer">No answer this time.</p>';
    }
    if (!r.sources.length) {
      els.passages.innerHTML = '';
      els.marginNote.textContent = '';
    }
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

  function renderChecks() {
    const c = state.run.checks;
    if (!c) return;
    const li = (ok, text) => `<li class="${ok ? 'ok' : 'warn'}">${ok ? ICON.ok : ICON.warn}<span>${text}</span></li>`;
    const items = [];
    let verdict;
    if (c.claims === 0) {
      verdict = c.said_no_info
        ? 'The model said these passages don\'t answer the question. Read them yourself with Passages only, or search all papers.'
        : 'There were no sentences to check.';
    } else {
      const uncited = c.claims - c.cited;
      const unsupported = c.claims - c.supported;
      const issues = (uncited > 0) + (unsupported > 0) + (c.numbers_missing.length > 0) + (c.invented.length > 0);
      verdict = issues === 0
        ? 'Every sentence cites a passage, and its key words appear there.'
        : `${plural(issues, 'thing')} worth checking. Flagged sentences have a red underline.`;
      items.push(li(uncited === 0, uncited === 0 ? 'Every sentence cites a passage' : `${plural(uncited, 'sentence')} without a citation`));
      items.push(li(unsupported === 0, unsupported === 0
        ? (c.claims === 1 ? 'The sentence matches the passage it cites' : `All ${c.claims} sentences match the passages they cite`)
        : `${c.supported} of ${c.claims} sentences match the passages they cite`));
      if (c.numbers_missing.length) items.push(li(false, `Not found in any passage: ${esc(c.numbers_missing.join(', '))}`));
      if (c.invented.length) items.push(li(false, `Cites passages that don't exist: ${esc(c.invented.join(', '))}`));
      if (c.said_no_info) items.push(li(false, 'Part of the answer says the passages don\'t cover the question'));
    }
    els.check.innerHTML = `
      <h3 id="checkTitle">Citation check</h3>
      <p class="check-verdict">${esc(verdict)}</p>
      ${items.length ? `<ul class="check-list">${items.join('')}</ul>` : ''}
      <p class="check-note">This compares words in each sentence with the passage it cites, so a flag means "look here," not "wrong."</p>`;
    els.check.hidden = false;
  }

  function applyFlags() {
    const r = state.run;
    const c = r.checks;
    if (!c) return;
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

  // ------------------------------------------------------------ evidence and the popover
  function bestEvidence(n, contextText) {
    const sents = state.run.sentences[n - 1] || [];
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

  function evidenceFor(chip) {
    return bestEvidence(+chip.dataset.n, state.run.ctx[+chip.dataset.ctx] || '');
  }

  function clearEvidence() {
    $$('.sent.lit', els.passages).forEach((s) => s.classList.remove('lit'));
    $$('.passage.focus', els.passages).forEach((p) => p.classList.remove('focus'));
    $$('.cite.active', els.prose).forEach((c) => c.classList.remove('active'));
  }

  function lightEvidence(n, ei) {
    clearEvidence();
    const li = $(`#passage-${n}`);
    if (!li) return null;
    li.classList.add('focus');
    const sent = $(`.sent[data-i="${ei}"]`, li);
    if (sent) requestAnimationFrame(() => sent.classList.add('lit'));
    return li;
  }

  function goToPassage(n, ei) {
    const li = lightEvidence(n, ei);
    if (!li) return;
    const text = $('.p-text', li);
    const sent = $(`.sent[data-i="${ei}"]`, li);
    if (text.dataset.clamped === 'true' && sent && sent.offsetTop + sent.offsetHeight > text.offsetTop + text.clientHeight + 2) {
      text.dataset.clamped = 'false';
      const b = $('.p-expand', li); b.textContent = 'Show less'; b.setAttribute('aria-expanded', 'true');
    }
    li.classList.remove('flash'); void li.offsetWidth; li.classList.add('flash');
    (sent || li).scrollIntoView({ block: 'center', behavior: reducedMotion() ? 'auto' : 'smooth' });
    li.focus({ preventScroll: true });
    state.run.pinned = { n, ei };
  }

  function openPopoverFor(chip) {
    clearTimeout(state.hideTimer);
    const r = state.run;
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
    const n = +chip.dataset.n;
    const s = r.sources[n - 1];
    if (!s) return;
    const ei = evidenceFor(chip);
    const quote = (r.sentences[n - 1] || [])[ei] || '';
    $$('.cite.active', els.prose).forEach((c) => c.classList.remove('active'));
    chip.classList.add('active');
    els.popover.innerHTML = `
      <div class="pop-head"><span class="p-num">${n}</span><strong>${esc(s.short)}</strong><span class="pop-where">${s.year ? `${s.year}, ` : ''}${esc(pageLabel(s))}</span></div>
      <p class="pop-label">Best-matching sentence in the passage</p>
      <blockquote class="pop-quote"><mark>${esc(quote.length > 420 ? `${quote.slice(0, 420)}…` : quote)}</mark></blockquote>
      <div class="pop-actions">
        <button type="button" class="link" data-act="goto" data-n="${n}" data-ei="${ei}">Show the passage</button>
        <a class="link" href="${esc(s.pdf)}" target="_blank" rel="noopener">Open PDF at ${esc(pageLabel(s, true))}</a>
      </div>`;
    place(chip);
    lightEvidence(n, ei);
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
      if (pin) lightEvidence(pin.n, pin.ei); else clearEvidence();
    }
  }

  // ------------------------------------------------------------ memo review
  function renderReview() {
    const m = state.run.memo;
    const approved = state.run.approved;
    const help = approved
      ? `Approved${approved.by ? ` by ${approved.by}` : ''} and downloaded. Download it again, or ask for more changes.`
      : `${m.revision ? `Draft ${m.revision + 1}. ` : ''}Ask for changes, or approve the memo to download it as a Markdown file.`;
    els.review.innerHTML = `
      <h3 id="reviewTitle">Review</h3>
      <p class="review-help">${esc(help)}</p>
      <label class="field-label" for="notes">Changes for the next draft</label>
      <textarea id="notes" rows="3" placeholder="For example: add the memory savings numbers, and say which hardware was tested."></textarea>
      <div class="review-row">
        <button type="button" class="btn secondary" data-act="revise">Revise draft</button>
        <span class="spacer"></span>
        <label class="visually-hidden" for="approver">Your name</label>
        <input id="approver" class="approver" type="text" placeholder="Your name" autocomplete="name" value="${esc(store.get('zayi.approver', ''))}">
        <button type="button" class="btn approve" data-act="approve">${approved ? 'Download again' : 'Approve and download'}</button>
      </div>
      ${m.notes.length ? `<details class="history"><summary>Changes asked for so far (${m.notes.length})</summary><ol>${m.notes.map((x) => `<li>${esc(x)}</li>`).join('')}</ol></details>` : ''}`;
    els.review.hidden = false;
  }

  function sourcesMarkdown() {
    return state.run.sources.map((s) => `[${s.n}] ${s.title} (arXiv ${s.paper_id}), ${pageLabel(s)}. ${s.pdf}`).join('\n');
  }

  function copyText() {
    const r = state.run;
    const head = r.mode === 'memo' ? `# Triage memo: ${r.question}` : `**${r.question}**`;
    return `${head}\n\n${r.answer.text.trim()}\n\nSources\n${sourcesMarkdown()}\n`;
  }

  function slug(s) {
    return s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 48) || 'memo';
  }

  function downloadMemo() {
    const r = state.run;
    const a = r.approved;
    const date = new Date(a.at).toLocaleDateString('en-US', { year: 'numeric', month: 'long', day: 'numeric' });
    const revs = r.memo.revision ? `, after ${plural(r.memo.revision, 'revision')}` : '';
    const text = `# Triage memo: ${r.question}\n\nApproved by ${a.by || 'the reviewer'} on ${date}. Drafted with Zayi Research Desk from ${plural(r.sources.length, 'passage')}${revs}.\n\n${r.answer.text.trim()}\n\n## Sources\n\n${sourcesMarkdown()}\n`;
    const url = URL.createObjectURL(new Blob([text], { type: 'text/markdown' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = `zayi-memo-${slug(r.question)}.md`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  }

  async function copyToClipboard(text, button) {
    try {
      await navigator.clipboard.writeText(text);
    } catch (err) {
      const ta = document.createElement('textarea');
      ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.append(ta); ta.select(); document.execCommand('copy'); ta.remove();
    }
    const label = button.textContent;
    button.textContent = 'Copied';
    setTimeout(() => { button.textContent = label; }, 1800);
  }

  function onAction(e) {
    const b = e.target.closest('[data-act]');
    if (!b) return;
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
        ask({ question: r.question, mode: r.mode, reuse: true });
        break;
      case 'passages':
        setMode('search');
        ask({ question: r.question, mode: 'search', reuse: true });
        break;
      case 'revise': {
        const notes = $('#notes', els.review).value.trim();
        if (!notes) { $('#notes', els.review).focus(); $('.review-help', els.review).textContent = 'Write what should change first.'; return; }
        r.memo.notes.push(notes);
        r.memo.revision += 1;
        ask({ question: r.question, mode: 'memo', reuse: true, notes, draft: r.memo.draft, keepMemo: true });
        break;
      }
      case 'approve': {
        const by = $('#approver', els.review).value.trim();
        store.set('zayi.approver', by);
        if (!r.approved) r.approved = { by, at: Date.now() };
        else r.approved.by = by || r.approved.by;
        const date = new Date(r.approved.at).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
        els.stamp.textContent = `Approved${r.approved.by ? ` by ${r.approved.by}` : ''}, ${date}`;
        els.stamp.hidden = false;
        downloadMemo();
        renderReview();
        announce('Memo approved and downloaded.');
        break;
      }
      default:
        break;
    }
  }

  // ------------------------------------------------------------ banner, announcements
  function showBanner(message, tone = 'warn', actions = []) {
    els.banner.dataset.tone = tone;
    els.banner.innerHTML = `<p>${esc(message)}</p>${actions.map((a) => `<button type="button" class="btn small secondary" data-act="${a.act}">${esc(a.label)}</button>`).join('')}`;
    els.banner.hidden = false;
  }
  function hideBanner() { els.banner.hidden = true; els.banner.innerHTML = ''; }
  function announce(text) { els.live.textContent = ''; setTimeout(() => { els.live.textContent = text; }, 50); }

  init();
})();
