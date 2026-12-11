/* Test results: the team's evaluation runs (eval/results/*.jsonl) side by side.
   A dumbbell chart compares two runs on each measure; the table below goes question by
   question, and a question opens both answers with their citations and checks. */
import { $, $$, ICON, esc, ordinal, pct, plural } from './util.js';
import { renderMarkdown } from './markdown.js';

const MEASURES = [
  { key: 'paper_hit', label: 'Found the right paper in the top 5 passages', count: true },
  { key: 'cited_paper', label: 'Cited the right paper', count: true },
  { key: 'has_citation', label: 'Included at least one citation', count: true },
  { key: 'keyword_coverage', label: 'Mentioned the expected key terms', note: 'average share of the terms' },
  { key: 'answered', label: "Answered instead of saying the sources don't cover it", count: true, from: (m) => (m.said_no_info == null ? null : 1 - m.said_no_info) },
  { key: 'grounded_share', label: 'Sentences backed by the passage they cite', note: 'average share of sentences' },
];

let ctx = null;
let data = null;
const ui = { before: null, after: null, filter: 'all', open: null };

/**
 * @param {HTMLElement} root
 * @param {{info: object, registerDoc: Function, askInDesk: Function, passageHtml: Function}} context
 */
export async function renderEval(root, context) {
  ctx = context;
  root.innerHTML = '<p class="eval-loading">Loading the saved test runs…</p>';
  try {
    const res = await fetch('/api/eval');
    data = await res.json();
  } catch (err) {
    root.innerHTML = '<p class="eval-empty">Couldn\'t load the test results. Is python app.py still running?</p>';
    return;
  }
  const runs = data.runs.filter((r) => r.rows > 0);
  if (!runs.length) {
    root.innerHTML = `<div class="eval-empty"><p><strong>No saved test runs yet.</strong></p>
      <p>Run <code>python eval/run_qa.py --out eval/results/final_pipeline.jsonl</code> from the repo folder, then open this page again.
      Every run saved in <code>eval/results</code> shows up here.</p></div>`;
    return;
  }
  // Default comparison: the baseline against the final pipeline, when those runs are saved.
  const named = (n) => runs.find((r) => r.name === n)?.name;
  if (!runs.find((r) => r.name === ui.after)) ui.after = named('final_pipeline') || runs[runs.length - 1].name;
  if (!runs.find((r) => r.name === ui.before) || ui.before === ui.after) {
    const others = runs.filter((r) => r.name !== ui.after);
    ui.before = others.length ? (named('baseline_old_prompt') || others[0].name) : null;
  }
  draw(root);
}

function run(name) { return data.runs.find((r) => r.name === name) || null; }
function shown() { return [ui.before, ui.after].filter(Boolean).map(run).filter(Boolean); }

function value(m, metric) {
  if (!m) return null;
  return metric.from ? metric.from(m.metrics) : m.metrics[metric.key];
}

function draw(root) {
  const runs = data.runs.filter((r) => r.rows > 0);
  const [a, b] = [run(ui.before), run(ui.after)];
  const total = data.total || Math.max(...runs.map((r) => r.rows));
  const scope = shown().map((r) => `${esc(r.label)}: ${r.rows < total ? `${r.rows} of ${total} questions so far` : `all ${r.rows} questions`}${r.errors ? `, ${plural(r.errors, 'error')}` : ''}`).join('. ');
  const picker = runs.length > 2 ? `
    <div class="run-picker">
      <label>Compare <select id="runBefore">${runs.map((r) => `<option value="${esc(r.name)}"${r.name === ui.before ? ' selected' : ''}>${esc(r.label)}</option>`).join('')}</select></label>
      <label>with <select id="runAfter">${runs.map((r) => `<option value="${esc(r.name)}"${r.name === ui.after ? ' selected' : ''}>${esc(r.label)}</option>`).join('')}</select></label>
    </div>` : '';
  root.innerHTML = `
    <p class="eval-scope">${scope}.</p>
    ${picker}
    ${chart(a, b)}
    <section class="eval-questions" aria-labelledby="qTitle">
      <div class="eval-questions-head">
        <h2 id="qTitle">Question by question</h2>
        <div class="filters" role="group" aria-label="Show">${filters(a, b)}</div>
      </div>
      <div class="qtable-wrap">${table(a, b)}</div>
    </section>`;
  $('#runBefore', root)?.addEventListener('change', (e) => { ui.before = e.target.value; ui.open = null; draw(root); });
  $('#runAfter', root)?.addEventListener('change', (e) => { ui.after = e.target.value; ui.open = null; draw(root); });
  root.onclick = (e) => {
    const f = e.target.closest('[data-filter]');
    if (f) { ui.filter = f.dataset.filter; ui.open = null; draw(root); return; }
    const q = e.target.closest('[data-q-open]');
    if (q) { toggleQuestion(root, q.dataset.qOpen); return; }
    const askBtn = e.target.closest('[data-ask]');
    if (askBtn) ctx.askInDesk(askBtn.dataset.ask);
  };
  bindTips(root);
  if (ui.open) toggleQuestion(root, ui.open, true);
}

// ------------------------------------------------------------ the dumbbell chart
function chart(a, b) {
  const rows = MEASURES.map((m) => ({ m, va: value(a, m), vb: value(b, m) })).filter((r) => r.vb != null || r.va != null);
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const legend = [a, b].filter(Boolean).map((r, i) => `<li><span class="dot ${a && i === 0 ? 'before' : 'after'}" aria-hidden="true"></span>${esc(r.label)}${r.note ? ` <span class="legend-note">${esc(r.note)}</span>` : ''}</li>`).join('');
  const body = rows.map(({ m, va, vb }, i) => {
    const left = Math.min(va ?? vb, vb ?? va) * 100;
    const right = Math.max(va ?? vb, vb ?? va) * 100;
    const aria = `${m.label}: ${[a && `${a.label} ${pct(va)}`, b && `${b.label} ${pct(vb)}`].filter(Boolean).join(', ')}`;
    return `
      <li class="db-row" style="--i:${i}">
        <span class="db-label">${esc(m.label)}${m.note ? `<span class="db-note">${esc(m.note)}</span>` : ''}</span>
        <span class="db-track" role="img" aria-label="${esc(aria)}">
          ${a && va != null && vb != null ? `<span class="db-line" style="left:${left}%; width:${right - left}%"></span>` : ''}
          ${a && va != null ? `<span class="db-dot before" style="left:${va * 100}%" tabindex="0" data-tip="${esc(tip(a, m, va))}"></span>` : ''}
          ${vb != null ? `<span class="db-dot after" style="left:${vb * 100}%" tabindex="0" data-tip="${esc(tip(b, m, vb))}"></span>` : ''}
        </span>
        <span class="db-value">${pct(vb)}</span>
      </li>`;
  }).join('');
  const numbers = `
    <details class="db-table"><summary>Show the numbers</summary>
      <table><thead><tr><th scope="col">Measure</th>${a ? `<th scope="col">${esc(a.label)}</th>` : ''}<th scope="col">${esc(b.label)}</th>${a ? '<th scope="col">Change</th>' : ''}</tr></thead>
      <tbody>${rows.map(({ m, va, vb }) => `<tr><th scope="row">${esc(m.label)}</th>${a ? `<td>${pct(va)}</td>` : ''}<td>${pct(vb)}</td>${a ? `<td>${va != null && vb != null ? signed(Math.round((vb - va) * 100)) : '–'}</td>` : ''}</tr>`).join('')}</tbody></table>
    </details>`;
  return `
    <figure class="dumbbell">
      <figcaption>
        <span class="chart-title">${a ? `${esc(a.label)} and ${esc(b.label)}` : esc(b.label)}, share of the answerable questions</span>
        <ul class="legend">${legend}</ul>
      </figcaption>
      <div class="db-axis" aria-hidden="true"><span class="db-label"></span><span class="db-ticks">${ticks.map((t) => `<span style="left:${t * 100}%">${t * 100}%</span>`).join('')}</span><span class="db-value"></span></div>
      <ol class="db-rows">${body}</ol>
      ${numbers}
    </figure>`;
}

const signed = (n) => (n > 0 ? `+${n} points` : n < 0 ? `${n} points` : 'no change');

function tip(r, m, v) {
  if (m.count) {
    const n = Math.round(v * (m.key === 'has_citation' || m.key === 'answered' ? r.rows : answerable(r)));
    return `${r.label}: ${pct(v)} (${n} of ${m.key === 'has_citation' || m.key === 'answered' ? r.rows : answerable(r)})`;
  }
  return `${r.label}: ${pct(v)} ${m.note || ''}`.trim();
}

function answerable(r) {
  return data.questions.filter((q) => q.paper_id && q.results[r.name] && !q.results[r.name].error).length || r.rows;
}

function bindTips(root) {
  let tipEl = $('.db-tip', root);
  if (!tipEl) { tipEl = document.createElement('div'); tipEl.className = 'db-tip'; tipEl.hidden = true; root.append(tipEl); }
  const show = (dot) => {
    tipEl.textContent = dot.dataset.tip;
    tipEl.hidden = false;
    const d = dot.getBoundingClientRect();
    const r = root.getBoundingClientRect();
    tipEl.style.left = `${d.left + d.width / 2 - r.left}px`;
    tipEl.style.top = `${d.top - r.top - 8}px`;
  };
  $$('.db-dot', root).forEach((dot) => {
    dot.addEventListener('mouseenter', () => show(dot));
    dot.addEventListener('focus', () => show(dot));
    dot.addEventListener('mouseleave', () => { tipEl.hidden = true; });
    dot.addEventListener('blur', () => { tipEl.hidden = true; });
  });
}

// ------------------------------------------------------------ question table
function status(q, res) {
  if (!res) return { kind: 'none', text: 'Not run yet' };
  if (res.error) return { kind: 'miss', text: 'Error' };
  if (!q.paper_id) {
    return res.abstained_correctly ? { kind: 'ok', text: 'Said the papers don\'t cover it' } : { kind: 'miss', text: 'Answered anyway' };
  }
  const found = res.paper_hit ? `Found ${ordinal(res.paper_rank || 1)}` : 'Not found';
  const cited = res.cited_paper ? 'cited' : res.said_no_info ? 'said not covered' : 'not cited';
  const kind = res.paper_hit && res.cited_paper ? 'ok' : res.paper_hit ? 'warn' : 'miss';
  return { kind, text: res.paper_hit ? `${found}, ${cited}` : found };
}

function changed(q, a, b) {
  if (!a || !b) return false;
  return status(q, q.results[a.name]).text !== status(q, q.results[b.name]).text;
}

function problem(q, b) {
  const s = status(q, q.results[b.name]);
  return s.kind === 'miss' || s.kind === 'warn';
}

function visible(a, b) {
  const qs = data.questions.filter((q) => (a && q.results[a.name]) || (b && q.results[b.name]));
  if (ui.filter === 'changed') return qs.filter((q) => changed(q, a, b));
  if (ui.filter === 'problems') return qs.filter((q) => problem(q, b));
  return qs;
}

function filters(a, b) {
  const qs = data.questions.filter((q) => (a && q.results[a.name]) || (b && q.results[b.name]));
  const opts = [['all', `All ${qs.length}`]];
  if (a) opts.push(['changed', `Changed (${qs.filter((q) => changed(q, a, b)).length})`]);
  opts.push(['problems', `Not right in ${b.label} (${qs.filter((q) => problem(q, b)).length})`]);
  return opts.map(([k, label]) => `<button type="button" class="chip-btn" data-filter="${k}" aria-pressed="${ui.filter === k}">${esc(label)}</button>`).join('');
}

function cell(q, r) {
  const s = status(q, q.results[r.name]);
  const icon = s.kind === 'ok' ? ICON.ok : s.kind === 'warn' ? ICON.warn : s.kind === 'miss' ? ICON.miss : '';
  return `<td class="st" data-kind="${s.kind}"><span class="st-in">${icon}${esc(s.text)}</span></td>`;
}

function table(a, b) {
  const qs = visible(a, b);
  if (!qs.length) return '<p class="eval-empty">No questions match this filter.</p>';
  const runs = [a, b].filter(Boolean);
  const famOf = Object.fromEntries(ctx.info.papers.map((p) => [p.id, p.family]));
  return `
    <table class="qtable">
      <thead><tr><th scope="col" class="num">#</th><th scope="col">Question</th><th scope="col">Paper</th>${runs.map((r) => `<th scope="col">${esc(r.label)}</th>`).join('')}</tr></thead>
      <tbody>${qs.map((q) => `
        <tr class="qrow" data-qid="${esc(q.id)}">
          <td class="num">${esc(q.id.replace(/^gt0?/, '').replace(/^un0?/, 'U').replace(/^q0?/, 'Q'))}</td>
          <td class="qtext"><button type="button" class="link q-open" data-q-open="${esc(q.id)}" aria-expanded="false">${esc(q.question)}</button></td>
          <td class="qpaper">${q.paper ? `<span class="fam-dot" style="--fam:var(--fam-${famIndex(famOf[q.paper_id])})" aria-hidden="true"></span>${esc(q.paper)}` : '<span class="muted">Not in the papers</span>'}</td>
          ${runs.map((r) => cell(q, r)).join('')}
        </tr>`).join('')}</tbody>
    </table>`;
}

const FAMS = { 'RAG methods': 1, Retrieval: 2, Agents: 3, 'Long context': 4, Evaluation: 5, Efficiency: 6 };
const famIndex = (f) => FAMS[f] || 0;

// ------------------------------------------------------------ one question in detail
async function toggleQuestion(root, qid, reopen = false) {
  const row = $(`.qrow[data-qid="${CSS.escape(qid)}"]`, root);
  const existing = $('.qdetail-row', root);
  const wasOpen = existing && existing.dataset.qid === qid;
  if (existing) {
    existing.remove();
    $$('.q-open[aria-expanded="true"]', root).forEach((x) => x.setAttribute('aria-expanded', 'false'));
    $$('.qrow.open', root).forEach((x) => x.classList.remove('open'));
  }
  if ((wasOpen && !reopen) || !row) { ui.open = null; return; }
  ui.open = qid;
  row.classList.add('open');
  $('.q-open', row).setAttribute('aria-expanded', 'true');
  const cols = row.children.length;
  row.insertAdjacentHTML('afterend', `<tr class="qdetail-row" data-qid="${esc(qid)}"><td colspan="${cols}"><div class="qdetail"><p class="eval-loading">Loading the answers…</p></div></td></tr>`);
  const box = $('.qdetail-row .qdetail', root);
  let d;
  try { d = await (await fetch(`/api/eval/${encodeURIComponent(qid)}`)).json(); } catch (err) {
    box.innerHTML = '<p class="eval-empty">Couldn\'t load this question.</p>'; return;
  }
  if (!d || d.error) { box.innerHTML = `<p class="eval-empty">${esc(d?.error || 'Not found.')}</p>`; return; }
  const want = [ui.before, ui.after].filter(Boolean);
  const runs = d.runs.filter((r) => want.includes(r.name)).sort((x, y) => want.indexOf(x.name) - want.indexOf(y.name));
  box.innerHTML = `
    <div class="qd-head">
      ${d.ground_truth ? `<div class="qd-truth"><p class="qd-label">Expected answer</p><p>${esc(d.ground_truth)}</p></div>` : ''}
      ${d.keywords?.length ? `<p class="qd-terms"><span class="qd-label">Key terms</span> ${d.keywords.map((k) => `<span class="term">${esc(k)}</span>`).join(' ')}</p>` : ''}
      <button type="button" class="btn small secondary" data-ask="${esc(d.question)}">Ask it in the desk</button>
    </div>
    <div class="qd-runs" data-count="${runs.length}">${runs.map((r) => runHtml(d, r)).join('')}</div>`;
}

function runHtml(d, r) {
  const docId = `eval-${r.name}-${d.id}`;
  const doc = ctx.registerDoc({ id: docId, sources: r.sources, ctx: [] });
  const { html, ctx: sentences } = renderMarkdown(r.answer || '', { sources: r.sources, doc: docId });
  doc.ctx = sentences;
  const c = r.checks;
  const found = (d.keywords || []).filter((k) => (r.answer || '').toLowerCase().includes(k.toLowerCase()));
  const st = status({ paper_id: d.paper_id }, r.result);
  return `
    <article class="qd-run">
      <header><p class="qd-run-name">${esc(r.label)}</p>${r.note ? `<p class="qd-run-note">${esc(r.note)}</p>` : ''}
        <p class="qd-status" data-kind="${st.kind}">${st.kind === 'ok' ? ICON.ok : st.kind === 'warn' ? ICON.warn : ICON.miss}${esc(st.text)}</p></header>
      <div class="prose small">${r.error ? `<p class="empty-answer">${esc(r.error)}</p>` : html || '<p class="empty-answer">No answer saved.</p>'}</div>
      <ul class="qd-facts">
        ${c ? `<li>${c.claims ? `${c.supported} of ${c.claims} sentences match the passage they cite` : 'No claims to check'}</li>` : ''}
        ${d.keywords?.length ? `<li>Key terms used: ${found.length} of ${d.keywords.length}</li>` : ''}
      </ul>
      ${r.sources.length ? `<details class="qd-sources"><summary>The ${plural(r.sources.length, 'passage')} it was given</summary>
        <ol class="passages compact" data-doc="${esc(docId)}">${r.sources.map((s) => ctx.passageHtml(doc, s)).join('')}</ol></details>`
    : '<p class="muted">This run didn\'t save its passages.</p>'}
    </article>`;
}
