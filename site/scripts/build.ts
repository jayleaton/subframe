import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { build } from 'esbuild';
import { absoluteUrl, basePath, brand, siteUrlIsPlaceholder } from '../src/brand.ts';
import { labelRepoLinks } from '../src/html.ts';
import { docsPage, markdownPath, notFoundPage } from '../src/pages/docs.ts';
import { landingPage } from '../src/pages/landing.ts';
import { checkCoverage, checkSite } from './check.ts';
import { loadDocs, metaDescription, searchIndex } from './docs.ts';
import { ogSvg, renderPng } from './og.ts';
import { loadSnippets } from './snippets.ts';

const site = join(import.meta.dirname, '..');
const root = join(site, '..');
const dist = join(site, 'dist');
const require = createRequire(import.meta.url);

const docs = loadDocs(root);
const files = new Map<string, string | Uint8Array>();

files.set('index.html', landingPage(loadSnippets(root)));
files.set('404.html', notFoundPage());
for (const doc of docs) {
  files.set(`${doc.path.slice(1)}index.html`, docsPage(docs, doc, metaDescription(doc.description)));
  files.set(markdownPath(doc).slice(1), doc.markdown);
}
files.set('llms.txt', docs.find((doc) => doc.source === 'llms.txt')?.markdown ?? '');
files.set('search.json', JSON.stringify(searchIndex(docs)));

const bundle = await build({
  entryPoints: { site: join(site, 'src/client/main.ts'), 'site-css': join(site, 'src/styles/site.css') },
  bundle: true,
  minify: true,
  write: false,
  outdir: dist,
  format: 'esm',
  target: 'es2022',
  external: ['*.woff2'],
});
for (const output of bundle.outputFiles) {
  files.set(output.path.endsWith('.css') ? 'site.css' : 'site.js', output.text);
}

const svg = ogSvg();
files.set('og-card.svg', svg);
files.set('og-card.png', await renderPng(svg));
files.set(
  'favicon.svg',
  `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="10" fill="#0b1524"/><path fill="#7db1ff" d="M14 12h36v14H14z"/><path fill="#fff" d="M6 30h52v4H6z"/><path fill="#ff5a26" d="M14 38h36v14H14z"/></svg>`,
);
files.set('robots.txt', `User-agent: *\nAllow: /\nSitemap: ${absoluteUrl('/sitemap.xml')}\n`);
files.set(
  'sitemap.xml',
  `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${['/', ...docs.map((doc) => doc.path)].map((path) => `<url><loc>${absoluteUrl(path)}</loc></url>`).join('')}</urlset>\n`,
);
files.set('.nojekyll', '');

const fonts = {
  'archivo.woff2': '@fontsource-variable/archivo/files/archivo-latin-standard-normal.woff2',
  'commit-mono-400.woff2': '@fontsource/commit-mono/files/commit-mono-latin-400-normal.woff2',
  'commit-mono-700.woff2': '@fontsource/commit-mono/files/commit-mono-latin-700-normal.woff2',
};
for (const [name, source] of Object.entries(fonts)) files.set(`fonts/${name}`, readFileSync(require.resolve(source)));

if (brand.repoPrivate) {
  for (const [path, body] of files) {
    if (typeof body !== 'string') continue;
    if (path.endsWith('.html')) files.set(path, labelRepoLinks(body, brand.repoUrl));
    else if (/\.md$|^llms\.txt$/.test(path) && body.includes(brand.repoUrl)) {
      files.set(path, `${body.trimEnd()}\n\n> The repository is private for now. Links to ${brand.repoUrl} need access.\n`);
    }
  }
}
checkSite(files);
checkCoverage(readFileSync(join(root, 'llms.txt'), 'utf8'), docs, files);

rmSync(dist, { recursive: true, force: true });
for (const [path, body] of files) {
  mkdirSync(dirname(join(dist, path)), { recursive: true });
  writeFileSync(join(dist, path), body);
}
console.log(`${brand.name}: ${docs.length} docs pages, ${files.size} files, base "${basePath}/" -> dist/`);
if (siteUrlIsPlaceholder) console.warn(`Not ready to deploy: siteUrl in src/brand.ts is still ${brand.siteUrl}`);
