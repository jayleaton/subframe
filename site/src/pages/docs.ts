import type { DocPage } from '../../scripts/docs.ts';
import { brand, sourceUrl, url } from '../brand.ts';
import { each, esc } from '../html.ts';
import { page, siteFooter, siteHeader } from './layout.ts';

export const markdownPath = (doc: DocPage) => `${doc.path.replace(/\/$/, '')}.md`;

function sidebar(docs: DocPage[], current: DocPage): string {
  const groups = [...new Set(docs.map((doc) => doc.group))];
  return each(
    groups,
    (group) => `<section><h2>${esc(group)}</h2><ul>${each(
      docs.filter((doc) => doc.group === group),
      (doc) =>
        `<li><a href="${url(doc.path)}"${doc === current ? ' aria-current="page"' : ''}>${esc(doc.navTitle)}</a></li>`,
    )}</ul></section>`,
  );
}

function pager(docs: DocPage[], current: DocPage): string {
  const index = docs.indexOf(current);
  const link = (doc: DocPage | undefined, label: string, rel: string) =>
    doc ? `<a rel="${rel}" href="${url(doc.path)}"><span>${label}</span>${esc(doc.navTitle)}</a>` : '<span></span>';
  return `<nav class="pager" aria-label="More pages">${link(docs[index - 1], 'Previous', 'prev')}${link(docs[index + 1], 'Next', 'next')}</nav>`;
}

export function docsPage(docs: DocPage[], doc: DocPage, description: string): string {
  const toc = doc.headings.filter((heading) => heading.depth === 2 || heading.depth === 3);
  const body = `${siteHeader({ docs: true })}
<div class="docs wrap">
<button class="drawer-open" type="button" data-drawer aria-expanded="false" aria-controls="docs-nav"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M1 4h14M1 8h14M1 12h14"/></svg><span>${esc(doc.group)}</span> ${esc(doc.navTitle)}</button>
<nav class="docs-nav" id="docs-nav" aria-label="Docs">${sidebar(docs, doc)}</nav>
<main id="main" class="prose">
<div class="line"><span>${String(docs.indexOf(doc) + 1).padStart(2, '0')} &nbsp; / &nbsp; ${esc(doc.group)}</span><span class="path">${esc(doc.source)}</span></div>
${doc.html}
<p class="source"><a href="${sourceUrl(doc.source)}">Source on GitHub</a><a href="${url(markdownPath(doc))}">View as Markdown</a></p>
${pager(docs, doc)}
</main>
<aside class="toc" aria-label="On this page">${toc.length > 1 ? `<h2>On this page</h2><ul>${each(toc, (heading) => `<li class="d${heading.depth}"><a href="#${heading.id}">${esc(heading.text)}</a></li>`)}</ul>` : ''}</aside>
</div>
${siteFooter({ docs: true })}`;
  return page({
    title: `${doc.navTitle} | ${brand.name} docs`,
    description,
    path: doc.path,
    body,
    bodyClass: 'is-docs',
  });
}

export function notFoundPage(): string {
  return page({
    title: `Page not found | ${brand.name}`,
    description: 'This page does not exist.',
    path: '/404.html',
    index: false,
    bodyClass: 'is-docs',
    body: `${siteHeader({ docs: true })}<main id="main" class="not-found wrap"><p class="label">404</p><h1>There is no page here</h1><p>The address may be old or mistyped. Search the docs, or start from the overview.</p><p><a class="key" href="${url('/docs/')}">Go to the docs</a></p></main>${siteFooter({ docs: true })}`,
  });
}
