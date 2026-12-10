/* A small Markdown renderer for answers and memos, with math (KaTeX) and citation chips.
   Everything is escaped first, so model output can't inject HTML. Each sentence becomes a
   <span class="as" data-ctx> so the citation check can mark it, and its plain text goes into
   `ctx`, so a citation chip can find the passage sentence that best matches its claim. */
import { CITE_RE, esc, famVar, pageLabel, stripCites } from './util.js';

const MARK_OPEN = '\u0002';
const MARK_CLOSE = '\u0003';
const MARK_RE = /\u0002(\d+)\u0003/g;

function protectMath(text, math) {
  const keep = (tex, display) => { math.push({ tex: tex.trim(), display }); return `${MARK_OPEN}${math.length - 1}${MARK_CLOSE}`; };
  return text
    .replace(/\$\$([^$]+?)\$\$/g, (m, tex) => keep(tex, true))
    .replace(/\\\[([\s\S]+?)\\\]/g, (m, tex) => keep(tex, true))
    .replace(/\\\((.+?)\\\)/g, (m, tex) => keep(tex, false))
    .replace(/(^|[^\\$])\$(?!\s)([^$\n]+?)(?<![\s\\])\$(?!\d)/g, (m, pre, tex) => pre + keep(tex, false));
}

export function mathHtml(item) {
  if (window.katex) {
    try {
      return window.katex.renderToString(item.tex, { displayMode: item.display, throwOnError: false, strict: 'ignore' });
    } catch (err) { /* fall through to the source */ }
  }
  return `<code class="tex">${esc(item.tex)}</code>`;
}

/**
 * @param {string} md
 * @param {{sources?: object[], doc?: string}} opts  doc: which answer the chips belong to
 * @returns {{html: string, ctx: string[]}}
 */
export function renderMarkdown(md, { sources = [], doc = 'main' } = {}) {
  const ctx = [];
  const math = [];
  const out = [];
  let para = [];
  let list = null;
  const flushPara = () => { if (para.length) { out.push(`<p>${inline(para.join(' '))}</p>`); para = []; } };
  const flushList = () => {
    if (list) { out.push(`<${list.type}>${list.items.map((t) => `<li>${inline(t)}</li>`).join('')}</${list.type}>`); list = null; }
  };
  const flush = () => { flushPara(); flushList(); };

  const lines = protectMath(String(md || '').replace(/\r\n?/g, '\n'), math).split('\n');
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    let m;
    if (/^\s*```/.test(line)) {
      flush();
      const code = [];
      for (i += 1; i < lines.length && !/^\s*```/.test(lines[i]); i += 1) code.push(lines[i]);
      out.push(`<pre><code>${esc(restore(code.join('\n'), math, true))}</code></pre>`);
    } else if ((m = line.match(/^\s*(#{1,6})\s+(.*?)\s*#*\s*$/))) {
      flush();
      const tag = m[1].length <= 2 ? 'h3' : 'h4';
      out.push(`<${tag}>${esc(restore(m[2].replace(/\*\*/g, ''), math, true))}</${tag}>`);
    } else if ((m = line.match(/^\s*\*\*([^*]{2,80})\*\*:?\s*$/))) {
      flush();
      out.push(`<h4>${esc(restore(m[1], math, true))}</h4>`);
    } else if (/^\s*\|.*\|\s*$/.test(line) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
      flush();
      const rows = [line];
      for (i += 2; i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i]); i += 1) rows.push(lines[i]);
      i -= 1;
      out.push(table(rows));
    } else if ((m = line.match(/^\s*>\s?(.*)$/))) {
      flush();
      out.push(`<blockquote><p>${inline(m[1])}</p></blockquote>`);
    } else if (/^\s*(-{3,}|\*{3,})\s*$/.test(line)) {
      flush();
    } else if ((m = line.match(/^\s*[-*•]\s+(.*)$/))) {
      flushPara();
      if (!list || list.type !== 'ul') { flushList(); list = { type: 'ul', items: [] }; }
      list.items.push(m[1]);
    } else if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) {
      flushPara();
      if (!list || list.type !== 'ol') { flushList(); list = { type: 'ol', items: [] }; }
      list.items.push(m[1]);
    } else if (!line.trim()) {
      flush();
    } else if (list && /^\s{2,}\S/.test(line)) {
      list.items[list.items.length - 1] += ` ${line.trim()}`;
    } else if ((m = line.match(/^\s*\u0002(\d+)\u0003\s*$/)) && math[+m[1]]?.display) {
      flush();
      out.push(`<div class="math-block">${mathHtml(math[+m[1]])}</div>`);
    } else {
      flushList(); para.push(line.trim());
    }
  }
  flush();
  return { html: out.join(''), ctx };

  function table(rows) {
    const cells = (row) => row.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
    const [head, ...body] = rows.map(cells);
    return `<div class="table-wrap"><table><thead><tr>${head.map((c) => `<th>${inline(c)}</th>`).join('')}</tr></thead>
      <tbody>${body.map((r) => `<tr>${r.map((c) => `<td>${inline(c)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  }

  function inline(text) {
    // Split into sentences, keeping citation groups that follow the full stop with their sentence.
    const segs = text.replace(/([.!?]["”’)]?)((?:\s*\[\d+(?:\s*,\s*\d+)*\])*)\s+(?=[A-Z(“"\u0002])/g, '$1$2\u0001').split('\u0001');
    return segs.map((seg) => {
      const plain = restore(stripCites(seg), math, true).replace(/\*\*|__/g, '').replace(/\s+/g, ' ').trim();
      const id = ctx.push(plain) - 1;
      let h = esc(seg);
      h = h.replace(/`([^`]+)`/g, '<code>$1</code>');
      h = h.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
      h = h.replace(/(^|[\s(])\*([^*\s][^*]*?)\*(?=[\s).,;:!?]|$)/g, '$1<em>$2</em>');
      h = h.replace(CITE_RE, (all, nums) => nums.split(',').map((x) => chip(+x.trim(), id)).join(''));
      h = h.replace(MARK_RE, (all, k) => mathHtml(math[+k]));
      return `<span class="as" data-ctx="${id}">${h}</span>`;
    }).join(' ');
  }

  function chip(n, ctxId) {
    const s = sources[n - 1];
    if (!s) {
      return sources.length
        ? `<span class="cite invalid" title="There is no passage ${n}" data-bad="${n}">${n}</span>`
        : `<span class="cite plain">${n}</span>`;
    }
    return `<button type="button" class="cite" data-n="${n}" data-ctx="${ctxId}" data-doc="${esc(doc)}"
      style="--fam:${famVar(s.family)}" aria-label="Passage ${n}: ${esc(s.short)}, ${esc(pageLabel(s, true))}">${n}</button>`;
  }
}

/** Put the TeX source back where a placeholder is (for plain text and code). */
function restore(text, math, asSource) {
  return String(text).replace(MARK_RE, (all, k) => (asSource ? ` ${math[+k]?.tex ?? ''} ` : all));
}

/** Markdown to plain text with [n] kept, for copying. */
export function plainText(md) {
  return String(md || '').replace(/\*\*([^*]+)\*\*/g, '$1').trim();
}
