import { startSearch } from './search.ts';

function startCopy() {
  document.addEventListener('click', async (event) => {
    const button = (event.target as Element).closest<HTMLButtonElement>('[data-copy]');
    if (!button) return;
    const code = button.parentElement?.querySelector('code')?.textContent ?? '';
    try {
      await navigator.clipboard.writeText(code);
      button.textContent = 'Copied';
    } catch {
      const selection = getSelection();
      const target = button.parentElement?.querySelector('code');
      if (target) selection?.selectAllChildren(target);
      button.textContent = 'Ctrl+C';
    }
    setTimeout(() => (button.textContent = 'Copy'), 1600);
  });
}

function startTheme() {
  document.querySelector('[data-theme-toggle]')?.addEventListener('click', () => {
    const root = document.documentElement;
    const dark = root.dataset['theme']
      ? root.dataset['theme'] === 'dark'
      : matchMedia('(prefers-color-scheme: dark)').matches;
    root.dataset['theme'] = dark ? 'light' : 'dark';
    try {
      localStorage.setItem('theme', root.dataset['theme']);
    } catch {
      // Private windows can refuse storage; the choice still applies to this page.
    }
  });
}

function startDrawer() {
  const button = document.querySelector<HTMLButtonElement>('[data-drawer]');
  const nav = document.getElementById('docs-nav');
  if (!button || !nav) return;
  const set = (open: boolean) => {
    button.setAttribute('aria-expanded', String(open));
    document.body.classList.toggle('drawer', open);
  };
  button.addEventListener('click', () => set(button.getAttribute('aria-expanded') !== 'true'));
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && document.body.classList.contains('drawer')) {
      set(false);
      button.focus();
    }
  });
  nav.querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest' });
}

function startToc() {
  const links = new Map(
    [...document.querySelectorAll<HTMLAnchorElement>('.toc a')].map((link) => [decodeURIComponent(link.hash.slice(1)), link]),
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

function startStarter() {
  const command = document.querySelector('[data-command]');
  const keys = document.querySelectorAll<HTMLButtonElement>('[data-lang]');
  for (const key of keys) {
    key.addEventListener('click', () => {
      for (const other of keys) other.setAttribute('aria-pressed', String(other === key));
      if (command) command.textContent = key.dataset['lang'] ?? '';
    });
  }
}

function startFigure() {
  const button = document.querySelector('[data-pause]');
  button?.addEventListener('click', () => {
    const paused = button.closest('figure')?.classList.toggle('paused');
    button.textContent = paused ? '▶ \u00a0 Play' : 'Ⅱ \u00a0 Pause';
  });
}

startCopy();
startTheme();
startStarter();
startFigure();
startDrawer();
startToc();
startSearch();
