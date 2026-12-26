import { commitUrl } from '../brand.ts';
import type { Source } from '../data/receipts.ts';
import { esc } from '../html.ts';

const revision = (source: Source) =>
  `Recorded ${source.date} at <a href="${commitUrl(source.revision)}"><code>${source.revision}</code></a>`;

/** One line saying when, at which revision and with which command a number was recorded. */
export const recorded = (source: Source, options: { command: boolean }) =>
  options.command ? `${revision(source)} with <code>${esc(source.command)}</code>.` : `${revision(source)}.`;
