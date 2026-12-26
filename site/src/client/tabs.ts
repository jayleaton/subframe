const read = (key: string) => {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
};

const write = (key: string, value: string) => {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Remembering the tab is a convenience only.
  }
};

const tabsIn = (list: Element) => [...list.querySelectorAll<HTMLButtonElement>('[role="tab"]')];

function select(list: Element, id: string) {
  const tabs = tabsIn(list);
  if (!tabs.some((tab) => tab.dataset['tab'] === id)) return;
  for (const tab of tabs) {
    const selected = tab.dataset['tab'] === id;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
    document.getElementById(tab.getAttribute('aria-controls') ?? '')?.toggleAttribute('hidden', !selected);
  }
}

/** Select a tab, and the same tab in every group that shares its sync key. */
function choose(list: Element, tab: HTMLButtonElement) {
  const id = tab.dataset['tab'] ?? '';
  const sync = tab.dataset['sync'];
  if (!sync) return select(list, id);
  const top = tab.getBoundingClientRect().top;
  for (const other of document.querySelectorAll('[role="tablist"]')) {
    if (other.querySelector(`[data-sync="${sync}"]`)) select(other, id);
  }
  scrollBy({ top: tab.getBoundingClientRect().top - top, behavior: 'instant' });
  write(sync, id);
}

export function startTabs() {
  for (const list of document.querySelectorAll('[role="tablist"]')) {
    const tabs = tabsIn(list);
    const saved = read(tabs[0]?.dataset['sync'] ?? '');
    if (saved) select(list, saved);
    list.addEventListener('click', (event) => {
      const tab = (event.target as Element).closest<HTMLButtonElement>('[role="tab"]');
      if (tab) choose(list, tab);
    });
    list.addEventListener('keydown', (event) => {
      const { key } = event as KeyboardEvent;
      const index = tabs.indexOf(document.activeElement as HTMLButtonElement);
      const next = {
        ArrowRight: index + 1,
        ArrowDown: index + 1,
        ArrowLeft: index - 1,
        ArrowUp: index - 1,
        Home: 0,
        End: tabs.length - 1,
      }[key];
      if (next === undefined || index < 0) return;
      event.preventDefault();
      const tab = tabs[(next + tabs.length) % tabs.length];
      if (!tab) return;
      choose(list, tab);
      tab.focus();
    });
  }
}
