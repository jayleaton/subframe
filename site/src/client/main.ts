import { startBatch } from './batch.ts';
import { startSearch } from './search.ts';
import { startTabs } from './tabs.ts';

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
      button.textContent = 'Press Ctrl+C';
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

function startDiagram() {
  for (const part of document.querySelectorAll<HTMLButtonElement>('[data-part]')) {
    part.addEventListener('click', () => {
      const owner = part.dataset['part'];
      for (const other of document.querySelectorAll(`[data-part="${owner}"]`)) {
        other.setAttribute('aria-pressed', String(other === part));
      }
      const detail = document.querySelector(`[data-detail-for="${owner}"]`);
      if (detail) detail.textContent = part.dataset['detail'] ?? '';
    });
  }
  document.querySelector('[data-part="shell"]:nth-child(3)')?.setAttribute('aria-pressed', 'true');
  document.querySelector('[data-part="core"]')?.setAttribute('aria-pressed', 'true');
}

function startFaults() {
  const board = document.querySelector('[data-faults]');
  const toggle = board?.querySelector('[data-faults-toggle]');
  const count = board?.querySelector('[data-faults-count]');
  if (!board || !toggle || !count) return;
  const total = board.querySelectorAll('li').length;
  toggle.addEventListener('click', () => {
    const planted = toggle.getAttribute('aria-checked') !== 'true';
    toggle.setAttribute('aria-checked', String(planted));
    board.classList.toggle('planted', planted);
    count.textContent = planted ? `${total} of ${total} faults caught` : `${total} of ${total} gates pass`;
  });
}

startCopy();
startTheme();
startTabs();
startDrawer();
startToc();
startDiagram();
startFaults();
startBatch();
startSearch();
