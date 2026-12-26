interface Entry {
  page: string;
  group: string;
  title: string;
  url: string;
  text: string;
}

const MAX_RESULTS = 12;

function score(entry: Entry, terms: string[]): number {
  const title = entry.title.toLowerCase();
  const page = entry.page.toLowerCase();
  const text = entry.text.toLowerCase();
  let total = 0;
  for (const term of terms) {
    const points =
      (title.includes(term) ? 10 : 0) + (title.startsWith(term) ? 5 : 0) + (page.includes(term) ? 4 : 0) + Math.min(text.split(term).length - 1, 5);
    if (!points) return 0;
    total += points;
  }
  return total;
}

/** Append `text` to `parent` with every search term wrapped in <mark>. */
function appendMarked(parent: Element, text: string, terms: string[]) {
  const escaped = terms.map((term) => term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  for (const part of text.split(new RegExp(`(${escaped.join('|')})`, 'gi'))) {
    if (terms.includes(part.toLowerCase())) {
      const mark = document.createElement('mark');
      mark.textContent = part;
      parent.append(mark);
    } else parent.append(part);
  }
}

function excerpt(text: string, terms: string[]): string {
  const at = Math.max(0, text.toLowerCase().indexOf(terms[0] ?? ''));
  const start = Math.max(0, at - 40);
  return `${start ? '...' : ''}${text.slice(start, start + 150)}${start + 150 < text.length ? '...' : ''}`;
}

export function startSearch() {
  const dialog = document.getElementById('search') as HTMLDialogElement | null;
  const input = document.getElementById('search-input') as HTMLInputElement | null;
  const list = document.getElementById('search-results');
  const status = document.getElementById('search-status');
  if (!dialog || !input || !list || !status) return;
  let index: Entry[] | undefined;

  const render = () => {
    const terms = input.value.toLowerCase().split(/\s+/).filter(Boolean);
    list.replaceChildren();
    if (!terms.length || !index) {
      status.textContent = 'Try "kl-eval", "slot_commit_batch" or an error message.';
      return;
    }
    const results = index
      .map((entry) => ({ entry, points: score(entry, terms) }))
      .filter((result) => result.points > 0)
      .sort((a, b) => b.points - a.points)
      .slice(0, MAX_RESULTS);
    status.textContent = results.length ? '' : `Nothing matches "${input.value}". Try fewer or shorter words.`;
    for (const { entry } of results) {
      const item = document.createElement('li');
      const link = document.createElement('a');
      link.href = entry.url;
      const title = document.createElement('b');
      appendMarked(title, entry.title, terms);
      const where = document.createElement('small');
      where.textContent = `${entry.group} / ${entry.page}`;
      const text = document.createElement('span');
      appendMarked(text, excerpt(entry.text, terms), terms);
      link.append(where, title, text);
      item.append(link);
      list.append(item);
    }
  };

  const open = async () => {
    dialog.showModal();
    input.select();
    if (!index) {
      status.textContent = 'Loading...';
      try {
        const response = await fetch(document.body.dataset['search'] ?? '');
        if (!response.ok) throw new Error(String(response.status));
        index = (await response.json()) as Entry[];
      } catch {
        status.textContent = 'The search index did not load. Close this and try again.';
        return;
      }
    }
    render();
  };

  document.querySelector('[data-search-open]')?.addEventListener('click', open);
  input.addEventListener('input', render);
  input.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter') return;
    event.preventDefault();
    list.querySelector('a')?.click();
  });
  dialog.addEventListener('keydown', (event) => {
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
    const stops: HTMLElement[] = [input, ...list.querySelectorAll('a')];
    const at = stops.indexOf(document.activeElement as HTMLElement);
    const next = stops[at + (event.key === 'ArrowDown' ? 1 : -1)];
    if (!next) return;
    event.preventDefault();
    next.focus();
  });
  dialog.addEventListener('click', (event) => {
    if (event.target === dialog || (event.target as Element).closest('.search-results a')) dialog.close();
  });
  document.addEventListener('keydown', (event) => {
    const typing = (event.target as Element).closest('input, textarea, [contenteditable]');
    const shortcut = (event.key === '/' && !typing) || (event.key === 'k' && (event.metaKey || event.ctrlKey));
    if (!shortcut || dialog.open) return;
    event.preventDefault();
    void open();
  });
}
