import { basePath, brand, url } from '../src/brand.ts';
import type { DocPage } from './docs.ts';

/** Fail the build on dead internal links, dead anchors, duplicate ids or missing assets. */
export function checkSite(files: Map<string, string | Uint8Array>): void {
  const problems: string[] = [];
  const ids = new Map<string, Set<string>>();
  for (const [file, body] of files) {
    if (!file.endsWith('.html') || typeof body !== 'string') continue;
    const found = [...body.matchAll(/\sid="([^"]+)"/g)].map((match) => match[1] ?? '');
    ids.set(file, new Set(found));
    for (const id of new Set(found.filter((id, index) => found.indexOf(id) !== index))) {
      problems.push(`${file}: duplicate id ${id}`);
    }
  }
  for (const file of ids.keys()) {
    const body = files.get(file) as string;
    for (const [, href = ''] of body.matchAll(/\s(?:href|src)="([^"]+)"/g)) {
      if (/^[a-z]+:/i.test(href)) continue;
      const [path = '', anchor] = href.split('#');
      if (path && !path.startsWith(`${basePath}/`)) {
        problems.push(`${file}: link outside base path ${href}`);
        continue;
      }
      let target = path ? path.slice(basePath.length + 1) : file;
      if (target === '' || target.endsWith('/')) target += 'index.html';
      if (!files.has(target)) problems.push(`${file}: dead link ${href}`);
      else if (anchor && !ids.get(target)?.has(anchor)) problems.push(`${file}: dead anchor ${href}`);
    }
  }
  if (brand.repoPrivate) {
    for (const file of ids.keys()) {
      for (const [link, href = ''] of (files.get(file) as string).matchAll(/<a [^>]*href="([^"]*)"[^>]*>[\s\S]*?<\/a>/g)) {
        if (href.startsWith(brand.repoUrl) && !link.includes('(private repository)')) {
          problems.push(`${file}: unmarked private repo link ${href}`);
        }
      }
    }
  }
  if (problems.length) throw new Error(`site check failed:\n${problems.join('\n')}`);
}

/** Fail the build unless llms.txt, the published pages and the docs navigation list the same docs. */
export function checkCoverage(llms: string, docs: DocPage[], files: Map<string, string | Uint8Array>): void {
  const listed = new Set([...llms.matchAll(/\]\((docs\/[^)#\s]+\.md)/g)].map((match) => match[1] ?? ''));
  const published = docs.filter((doc) => doc.source.startsWith('docs/'));
  const problems = [...listed]
    .filter((source) => !published.some((doc) => doc.source === source))
    .map((source) => `llms.txt lists ${source}, which is not published`);
  for (const doc of published) {
    if (!listed.has(doc.source)) problems.push(`${doc.source} is published but missing from llms.txt`);
    for (const page of docs) {
      const html = files.get(`${page.path.slice(1)}index.html`) as string;
      const nav = html.match(/<nav class="docs-nav"[\s\S]*?<\/nav>/)?.[0] ?? '';
      if (!nav.includes(`href="${url(doc.path)}"`)) problems.push(`${page.path}: navigation lacks ${doc.path}`);
    }
  }
  if (problems.length) throw new Error(`docs coverage failed:\n${problems.join('\n')}`);
}
