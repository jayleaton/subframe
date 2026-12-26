import { basePath } from '../src/brand.ts';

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
  if (problems.length) throw new Error(`site check failed:\n${problems.join('\n')}`);
}
