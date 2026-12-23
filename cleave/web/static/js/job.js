// Job page: progress, results and search arrive as htmx fragments, so each
// part is set up when its markup lands on the page.

function initResults() {
  // Files and export: always open on wide screens, folded on phones.
  const extra = document.getElementById('job-extra');
  if (extra && window.matchMedia('(min-width: 1024px)').matches) extra.open = true;

  const tabs = [...document.querySelectorAll('[role="tab"]')];
  function select(tab, focus) {
    tabs.forEach((t) => {
      const on = t === tab;
      t.setAttribute('aria-selected', on);
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute('aria-controls')).hidden = !on;
    });
    if (focus) tab.focus();
    if (tab.id === 't-json') loadJson();
    if (tab.id === 't-search') document.getElementById('q').focus();
  }
  tabs.forEach((t, i) => {
    t.addEventListener('click', () => select(t));
    t.addEventListener('keydown', (e) => {
      const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
      if (d) { e.preventDefault(); select(tabs[(i + d + tabs.length) % tabs.length], true); }
    });
  });

  let jsonLoaded = false;
  async function loadJson() {
    if (jsonLoaded) return;
    jsonLoaded = true;
    const pre = document.getElementById('json-view');
    try {
      const r = await fetch(pre.dataset.src);
      pre.textContent = JSON.stringify(await r.json(), null, 2);
    } catch { pre.textContent = 'Could not load the JSON. Use "Open in a new tab".'; jsonLoaded = false; }
  }

  // Expand / collapse long chunks
  document.querySelectorAll('.expand').forEach((b) => b.addEventListener('click', () => {
    const body = document.getElementById(b.getAttribute('aria-controls'));
    const open = b.getAttribute('aria-expanded') === 'true';
    body.classList.toggle('is-clamped', open);
    b.setAttribute('aria-expanded', !open);
    b.textContent = open ? 'Show all' : 'Show less';
  }));

  // Filters: files (checkboxes) and how the chunk was cut (buttons)
  let strategy = '';
  function applyFilters() {
    const files = new Set([...document.querySelectorAll('.file-filter')].filter((c) => c.checked).map((c) => c.value));
    const anyFileFilter = document.querySelectorAll('.file-filter').length > 0;
    document.querySelectorAll('#p-chunks .chunk').forEach((a) => {
      const okFile = !anyFileFilter || files.has(a.dataset.file);
      const okStrat = !strategy || a.dataset.strategy === strategy;
      a.hidden = !(okFile && okStrat);
    });
  }
  document.querySelectorAll('.file-filter').forEach((c) => c.addEventListener('change', applyFilters));
  document.querySelectorAll('.strat-filter').forEach((b) => b.addEventListener('click', () => {
    strategy = b.dataset.strategy;
    document.querySelectorAll('.strat-filter').forEach((x) => {
      const on = x === b;
      x.setAttribute('aria-pressed', on);
      x.classList.toggle('btn-ink', on);
      x.classList.toggle('btn-line', !on);
    });
    applyFilters();
  }));

  // Jump to a chunk from a note or a search result
  window.omniGoto = (id) => {
    const el = document.getElementById(id);
    if (!el) return;
    document.querySelectorAll('.cutmap a').forEach((a) => a.classList.toggle('is-here', a.dataset.goto === id));
    select(document.getElementById('t-chunks'));
    el.closest('.chunk').hidden = false;
    el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    el.classList.add('is-flash');
    setTimeout(() => el.classList.remove('is-flash'), 1600);
  };
}

function initRetry() {
  const b = document.getElementById('retry-btn');
  b.addEventListener('click', async () => {
    b.disabled = true; b.textContent = 'Retrying…';
    const r = await fetch(`/api/jobs/${b.dataset.job}/retry`, { method: 'POST' });
    if (r.ok) { location.reload(); return; }
    const body = await r.json().catch(() => ({}));
    document.getElementById('retry-msg').textContent = body.detail || 'The job could not be retried.';
    b.disabled = false; b.textContent = 'Retry this job';
  });
}

function highlightMatches(box) {
  // Highlight the query's words inside text nodes only: content stays text.
  const words = (box.dataset.q || '').toLowerCase().match(/[\p{L}\p{N}][\p{L}\p{N}._-]*/gu) || [];
  const terms = [...new Set(words.filter((w) => w.length > 1))];
  if (!terms.length) return;
  const re = new RegExp('(' + terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')', 'giu');
  box.querySelectorAll('.hl').forEach((el) => {
    const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    nodes.forEach((node) => {
      const parts = node.nodeValue.split(re);
      if (parts.length < 2) return;
      const frag = document.createDocumentFragment();
      parts.forEach((part, i) => {
        if (i % 2) { const m = document.createElement('mark'); m.textContent = part; frag.appendChild(m); }
        else if (part) frag.appendChild(document.createTextNode(part));
      });
      node.replaceWith(frag);
    });
  });
}

document.addEventListener('click', (e) => {
  const a = e.target.closest('[data-goto]');
  if (!a) return;
  e.preventDefault();
  window.omniGoto(a.dataset.goto);
});

htmx.onLoad((el) => {
  if (el.querySelector('#p-chunks')) initResults();
  if (el.querySelector('#retry-btn')) initRetry();
  if (el.id === 'query-results') highlightMatches(el);
});
