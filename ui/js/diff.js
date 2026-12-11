/* Track changes between two drafts: a word-level diff (longest common subsequence). */
import { esc } from './util.js';

const MAX_TOKENS = 2500;

function tokens(text) {
  return String(text || '').match(/\s+|[^\s]+/g) || [];
}

/** [{op: 'same'|'add'|'del', text}] turning `before` into `after`. */
export function diffWords(before, after) {
  const a = tokens(before);
  const b = tokens(after);
  if (a.length > MAX_TOKENS || b.length > MAX_TOKENS) {
    return [{ op: 'del', text: before }, { op: 'add', text: after }];
  }
  const n = a.length;
  const m = b.length;
  const w = m + 1;
  const lcs = new Uint16Array((n + 1) * w);
  for (let i = n - 1; i >= 0; i -= 1) {
    for (let j = m - 1; j >= 0; j -= 1) {
      lcs[i * w + j] = a[i] === b[j] ? lcs[(i + 1) * w + j + 1] + 1 : Math.max(lcs[(i + 1) * w + j], lcs[i * w + j + 1]);
    }
  }
  const out = [];
  const push = (op, text) => {
    const last = out[out.length - 1];
    if (last && last.op === op) last.text += text; else out.push({ op, text });
  };
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) { push('same', a[i]); i += 1; j += 1; } else if (lcs[(i + 1) * w + j] >= lcs[i * w + j + 1]) {
      push('del', a[i]); i += 1;
    } else { push('add', b[j]); j += 1; }
  }
  while (i < n) { push('del', a[i]); i += 1; }
  while (j < m) { push('add', b[j]); j += 1; }
  return out;
}

/** The diff as HTML: the new text, with removed words struck through and new words marked. */
export function diffHtml(before, after) {
  const parts = diffWords(before, after);
  let added = 0;
  let removed = 0;
  const html = parts.map((p) => {
    const words = (p.text.match(/[^\s]+/g) || []).length;
    if (p.op === 'add') { added += words; return words ? `<ins>${esc(p.text)}</ins>` : esc(p.text); }
    if (p.op === 'del') { removed += words; return words ? `<del>${esc(p.text)}</del>` : ''; }
    return esc(p.text);
  }).join('');
  return { html, added, removed };
}
