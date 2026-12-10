/* The library as a star map seen through a telescope eyepiece. Each paper is a star (bigger star,
   longer paper) and each topic a constellation, named on the map. Picking stars picks which papers
   to search, the same as the paper menu in the question box. */
import { $$, badgeVar, esc, FAMILY, famVar } from './util.js';

// Where each paper sits in the eyepiece (percent of its width and height) and which side its label is on.
const LAYOUT = {
  '2312.10997': { x: 24, y: 36, side: 'r' }, // RAG survey
  '2310.11511': { x: 40, y: 22, side: 'r' }, // Self-RAG
  '2401.15884': { x: 47, y: 40, side: 'r' }, // CRAG
  '2005.11401': { x: 34, y: 50, side: 'l' }, // RAG
  '2210.03629': { x: 66, y: 22, side: 'r' }, // ReAct
  '2106.09685': { x: 78, y: 36, side: 'l' }, // LoRA
  '2205.14135': { x: 78, y: 60, side: 'l' }, // FlashAttention
  '2307.03172': { x: 46, y: 70, side: 'r' }, // Lost in the Middle
  '2004.04906': { x: 20, y: 62, side: 'r' }, // DPR
  '2309.15217': { x: 35, y: 83, side: 'r' }, // RAGAS
};
// Constellation lines between papers on the same topic.
const LINES = [
  ['2312.10997', '2310.11511'], ['2310.11511', '2401.15884'], ['2401.15884', '2005.11401'], ['2005.11401', '2312.10997'],
  ['2106.09685', '2205.14135'],
];
// Where to write a topic's name when it has more than one star.
const NAMES = {
  'RAG methods': { x: 25, y: 24 },
  Efficiency: { x: 88, y: 49 },
};

const SPIKES = 26; // papers this long (pages) get diffraction spikes, like the brightest stars in a telescope photo

function dial() {
  const ticks = [];
  for (let deg = 0; deg < 360; deg += 5) {
    const major = deg % 30 === 0;
    const a = (deg * Math.PI) / 180;
    const r1 = 47.6;
    const r2 = major ? 45.4 : 46.6;
    ticks.push(`<line x1="${(50 + r1 * Math.cos(a)).toFixed(2)}" y1="${(50 + r1 * Math.sin(a)).toFixed(2)}"
      x2="${(50 + r2 * Math.cos(a)).toFixed(2)}" y2="${(50 + r2 * Math.sin(a)).toFixed(2)}" class="${major ? 'major' : ''}"/>`);
  }
  return `
    <circle cx="50" cy="50" r="47.6" class="ring"/>
    <circle cx="50" cy="50" r="31" class="ring faint"/>
    <line x1="50" y1="5" x2="50" y2="44" class="cross"/><line x1="50" y1="56" x2="50" y2="95" class="cross"/>
    <line x1="5" y1="50" x2="44" y2="50" class="cross"/><line x1="56" y1="50" x2="95" y2="50" class="cross"/>
    ${ticks.join('')}`;
}

/** Draw the map. Returns nothing; clicks are handled by the page (data-id on each star). */
export function renderMap(papers, { stars, lines, dialEl }) {
  const most = Math.max(...papers.map((p) => p.pages || 10));
  const byId = Object.fromEntries(papers.map((p) => [p.id, p]));
  const perFamily = papers.reduce((acc, p) => ({ ...acc, [p.family]: (acc[p.family] || 0) + 1 }), {});
  dialEl.innerHTML = dial();

  lines.innerHTML = LINES.filter(([a, b]) => byId[a] && byId[b]).map(([a, b], i) => {
    const p = LAYOUT[a];
    const q = LAYOUT[b];
    return `<line x1="${p.x}" y1="${p.y}" x2="${q.x}" y2="${q.y}" data-fam="${FAMILY[byId[a].family] || 0}" pathLength="1" style="--i:${i}"/>`;
  }).join('');

  const starHtml = papers.map((p, i) => {
    const at = LAYOUT[p.id] || { x: 50, y: 50, side: 'r' };
    const r = 2.6 + 5.4 * ((p.pages || 10) / most);
    const single = perFamily[p.family] === 1;
    return `
      <button type="button" class="mstar${(p.pages || 0) >= SPIKES ? ' spiked' : ''}" data-id="${esc(p.id)}" data-fam="${FAMILY[p.family] || 0}"
        data-side="${at.side}" aria-pressed="false"
        style="--x:${at.x}%; --y:${at.y}%; --r:${(r / 4.32).toFixed(2)}cqw; --fam:${famVar(p.family)}; --famb:${badgeVar(p.family)}; --i:${i}">
        <span class="mstar-dot" aria-hidden="true"></span>
        <span class="mstar-label"><span class="mstar-name">${esc(p.short)}</span>${single ? `<span class="mstar-topic">${esc(p.family)}</span>` : ''}</span>
        <span class="visually-hidden">: ${esc(p.title)}, ${p.year}, ${p.pages} pages${single ? '' : `, ${esc(p.family)}`}</span>
      </button>`;
  }).join('');
  const names = Object.entries(NAMES).filter(([fam]) => perFamily[fam] > 1)
    .map(([fam, at]) => `<span class="constellation" data-fam="${FAMILY[fam] || 0}" style="--x:${at.x}%; --y:${at.y}%" aria-hidden="true">${esc(fam)}</span>`)
    .join('');
  stars.innerHTML = starHtml + names;
}

/** Light up one topic's constellation while its star is hovered or focused. */
export function hotFamily(root, fam) {
  $$('line[data-fam], .constellation', root).forEach((el) => el.classList.toggle('hot', fam != null && el.dataset.fam === String(fam)));
}
