const list = document.querySelector('#parts');
if (list) {
  const parts = [...list.children];
  const filters = document.querySelectorAll('[data-filter]');
  const query = document.querySelector('input[type=search]');
  const sort = document.querySelector('.sort');
  const names = parts.map(p =>
    [p.querySelector('summary'), p.querySelector('.nodes'), ...p.querySelectorAll('h4,.counts')]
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

  function reveal() {
    const target = document.getElementById(location.hash.slice(1));
    if (!target) return;
    if (target.hidden) {
      query.value = '';
      filter('all');
    }
    const detail = target.matches('details') ? target : target.querySelector('details');
    if (detail) detail.open = true;
    target.scrollIntoView({block:'start'});
  }
  window.addEventListener('hashchange', reveal);
  window.addEventListener('load', reveal);
  document.querySelectorAll('a[href^="#"]').forEach(link => {
    link.onclick = () => { if (link.getAttribute('href') === location.hash) reveal(); };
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
