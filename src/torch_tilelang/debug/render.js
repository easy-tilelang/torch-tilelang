const list = document.querySelector('#parts');
if (list) {
  const parts = [...list.children];
  const filters = document.querySelectorAll('[data-filter]');
  const query = document.querySelector('input[type=search]');
  const sort = document.querySelector('.sort');
  const names = parts.map(p =>
    [p.querySelector('.toggle'), p.querySelector('.nodes'), ...p.querySelectorAll('h4,.counts')]
      .map(node => node.textContent).join(' ').toLowerCase()
  );
  function filter(kind) {
    const term = query.value.toLowerCase().trim();
    filters.forEach(button => button.setAttribute('aria-pressed', button.dataset.filter === kind));
    parts.forEach((p, i) => {
      p.hidden = (kind !== 'all' && p.dataset.kind !== kind) || !names[i].includes(term);
    });
    document.querySelector('#empty').hidden = parts.some(p => !p.hidden);
  }
  filters.forEach(button => button.onclick = () => filter(button.dataset.filter));
  query.oninput = () => filter(document.querySelector('[aria-pressed=true]').dataset.filter);
  const label = sort.textContent.slice(0, -1);
  let sorted = false;
  sort.onclick = () => {
    sorted = !sorted;
    const ordered = sorted ? [...parts].sort((a,b) => b.dataset.value - a.dataset.value) : parts;
    for (const part of ordered) list.append(part);
    sort.textContent = label + (sorted ? '↓' : '↕');
  };

  // Keep one expansion state per button, including sources nested inside a launch.
  // Panel positions are assigned before sorting and are stable across preview reloads.
  const toggles = [...document.querySelectorAll('.toggle')];
  const key = 'tilelang:panels:' + location.pathname;
  let opened = new Set();
  let restored = false;
  try {
    const saved = sessionStorage.getItem(key);
    if (saved !== null) {
      opened = new Set(JSON.parse(saved));
      restored = true;
    }
  } catch { /* Storage may be unavailable in a sandboxed preview. */ }

  function expand(button, value) {
    button.setAttribute('aria-expanded', String(value));
    const index = toggles.indexOf(button);
    if (value) opened.add(index);
    else opened.delete(index);
    try {
      sessionStorage.setItem(key, JSON.stringify([...opened]));
    } catch { /* The current page still works without storage. */ }
  }
  toggles.forEach((button, index) => {
    button.setAttribute('aria-expanded', String(opened.has(index)));
    button.onclick = event => {
      // A double click is a single request. Keyboard activation has detail 0.
      if (event.detail <= 1) expand(button, !opened.has(index));
    };
  });

  function reveal(hash) {
    const target = document.getElementById(hash.slice(1));
    if (!target) return;
    if (target.hidden) {
      query.value = '';
      filter('all');
    }
    const button = target.querySelector('.toggle');
    if (button) expand(button, true);
    target.scrollIntoView({block:'start'});
  }
  window.addEventListener('hashchange', () => reveal(location.hash));
  window.addEventListener('load', () => {
    // A refresh should not undo a manual collapse or jump back to an old link.
    const [navigation] = performance.getEntriesByType('navigation');
    if (!restored || !navigation || navigation.type !== 'reload') reveal(location.hash);
  });
  document.querySelectorAll('a[href^="#"]').forEach(link => {
    link.onclick = event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      const hash = link.getAttribute('href');
      reveal(hash);
      if (hash !== location.hash) {
        try {
          history.pushState(null, '', hash);
        } catch { return; } // Leave native fragment navigation available in restricted previews.
      }
      event.preventDefault();
    };
  });

  document.querySelectorAll('.copy').forEach(button => {
    button.onclick = async () => {
      const code = button.nextElementSibling;
      try {
        await navigator.clipboard.writeText(code.textContent);
        button.textContent = '已复制';
      } catch {
        const selection = window.getSelection();
        selection.selectAllChildren(code);
        button.textContent = '已选中，请手动复制';
      }
      setTimeout(() => button.textContent = '复制代码', 2000);
    };
  });
}
const search = document.querySelector('#search');
if (search) {
  const cards = [...document.querySelectorAll('[data-search]')];
  search.oninput = () => {
    const term = search.value.toLowerCase().trim();
    for (const card of cards) {
      card.hidden = !(card.textContent + ' ' + card.dataset.search).toLowerCase().includes(term);
    }
    document.querySelector('#empty').hidden = cards.some(card => !card.hidden);
  };
}
