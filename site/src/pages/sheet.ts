import { brand, header } from '../brand.ts';
import { esc } from '../html.ts';

export const abiLabel = `ABI v${brand.abiVersion} · ${header}`;

/** The strip across the top of a drawing sheet. It repeats what the headings say, so it is hidden from screen readers. */
export const sheetTag = (label: string, meta: string) =>
  `<p class="sheet-tag" aria-hidden="true"><b>${esc(label)}</b><span>${esc(meta)}</span></p>`;

/** Landing sections in reading order; a section's sheet number is its place here. */
const sheets = ['ELEVATION', 'SETUP', 'ARCH', 'RECEIPTS', 'GATES', 'ASSEMBLY', 'FIELD TEST', 'PARTS', 'SELECTION', 'SIGN-OFF'] as const;

export const landingTag = (sheet: (typeof sheets)[number], meta: string) =>
  sheetTag(`SHEET ${String(sheets.indexOf(sheet) + 1).padStart(2, '0')} / ${sheet}`, meta).replace('sheet-tag', 'sheet-tag landing-tag');

/** The line where the server ends and your code starts. */
export const cutLine = () =>
  `<div class="cut"><code>${esc(header)}</code><span aria-hidden="true">SECTION A-A</span></div>`;
