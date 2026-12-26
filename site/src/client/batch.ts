const TICK_MS = 420;

/** Continuous batching in miniature: slots finish at different times and refill at once. */
export function startBatch() {
  const figure = document.querySelector('[data-batch]');
  const toggle = figure?.querySelector<HTMLButtonElement>('[data-batch-toggle]');
  if (!figure || !toggle) return;
  const rows = [...figure.querySelectorAll('.batch-row')].map((row) => [...row.querySelectorAll('i')]);
  const lengths = [14, 9, 12, 6, 11, 8, 13, 7];
  let next = rows.length;
  const slots = rows.map((cells, index) => ({
    done: cells.filter((cell) => cell.classList.contains('on')).length,
    length: lengths[index] ?? cells.length,
  }));

  const draw = () =>
    rows.forEach((cells, index) => {
      const slot = slots[index];
      if (!slot) return;
      cells.forEach((cell, at) => {
        cell.className = at >= slot.length ? 'off' : at < slot.done ? (at === slot.done - 1 ? 'on new' : 'on') : '';
      });
    });

  const tick = () => {
    for (const slot of slots) {
      if (slot.done >= slot.length) {
        slot.length = lengths[next % lengths.length] ?? 10;
        slot.done = 0;
        next += 1;
      }
      slot.done += 1;
    }
    draw();
  };

  let timer = 0;
  let playing = !matchMedia('(prefers-reduced-motion: reduce)').matches;
  let visible = true;
  const sync = () => {
    clearInterval(timer);
    if (playing && visible) timer = window.setInterval(tick, TICK_MS);
    toggle.textContent = playing ? 'Pause' : 'Play';
  };
  toggle.addEventListener('click', () => {
    playing = !playing;
    sync();
  });
  new IntersectionObserver(([entry]) => {
    visible = entry?.isIntersecting ?? true;
    sync();
  }).observe(figure);
  for (const slot of slots) slot.done = Math.min(slot.done, slot.length);
  draw();
  sync();
}
