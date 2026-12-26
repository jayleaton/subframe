function startCopy() {
  document.addEventListener('click', async (event) => {
    const button = event.target instanceof Element ? event.target.closest('[data-copy]') : null;
    if (!button) return;
    const target = button.parentElement?.querySelector('code');
    const code = target?.textContent ?? '';
    try {
      await navigator.clipboard.writeText(code);
      button.textContent = 'Copied';
    } catch {
      const selection = getSelection();
      if (target) selection?.selectAllChildren(target);
      button.textContent = 'Ctrl+C';
    }
    setTimeout(() => {
      button.textContent = 'Copy';
    }, 1600);
  });
}

function startDrawer() {
  const button = document.querySelector('[data-drawer]');
  const nav = document.getElementById('docs-nav');
  if (!button || !nav) return;
  const setOpen = (open) => {
    button.setAttribute('aria-expanded', String(open));
    document.body.classList.toggle('drawer', open);
  };
  button.addEventListener('click', () => setOpen(button.getAttribute('aria-expanded') !== 'true'));
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && document.body.classList.contains('drawer')) {
      setOpen(false);
      button.focus();
    }
  });
  nav.querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest' });
}

function startToc() {
  const links = new Map(
    [...document.querySelectorAll('.toc a')].map((link) => [decodeURIComponent(link.hash.slice(1)), link]),
  );
  if (!links.size) return;
  const headings = [...links.keys()].map((id) => document.getElementById(id)).filter((el) => el !== null);
  const update = () => {
    const current = headings.findLast((heading) => heading.getBoundingClientRect().top < 140) ?? headings[0];
    for (const [id, link] of links) link.classList.toggle('current', id === current?.id);
  };
  addEventListener('scroll', update, { passive: true });
  update();
}

function startFigure() {
  const button = document.querySelector('[data-pause]');
  button?.addEventListener('click', () => {
    const paused = button.closest('figure')?.classList.toggle('paused');
    button.textContent = paused ? '▶ \u00a0 Play' : 'Ⅱ \u00a0 Pause';
  });
}

function startSearchModal() {
  const dialog = document.getElementById('search');
  const input = document.getElementById('search-input');
  const list = document.getElementById('search-results');
  if (!(dialog instanceof HTMLDialogElement) || !(input instanceof HTMLInputElement) || !list) return;

  const openModal = () => {
    if (!dialog.open) dialog.showModal();
    input.focus();
    input.select();
  };

  document.querySelector('[data-search-open]')?.addEventListener('click', openModal);
  dialog.querySelector('[data-search-close]')?.addEventListener('click', () => dialog.close());

  input.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter') return;
    const first = list.querySelector('a');
    if (!first) return;
    event.preventDefault();
    first.click();
  });

  dialog.addEventListener('keydown', (event) => {
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
    const stops = [input, ...list.querySelectorAll('a')];
    const index = stops.indexOf(document.activeElement);
    const next = stops[index + (event.key === 'ArrowDown' ? 1 : -1)];
    if (!next) return;
    event.preventDefault();
    next.focus();
  });

  dialog.addEventListener('click', (event) => {
    if (event.target === dialog || (event.target instanceof Element && event.target.closest('.search-results a'))) {
      dialog.close();
    }
  });

  document.addEventListener('keydown', (event) => {
    const typing = event.target instanceof Element && event.target.closest('input, textarea, [contenteditable]');
    const shortcut = (event.key === '/' && !typing) || (event.key === 'k' && (event.metaKey || event.ctrlKey));
    if (!shortcut || dialog.open) return;
    event.preventDefault();
    openModal();
  });
}

startCopy();
startFigure();
startDrawer();
startToc();
startSearchModal();
