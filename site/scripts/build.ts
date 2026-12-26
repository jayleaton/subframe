import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { build } from 'esbuild';
import { basePath, brand } from '../src/brand.ts';
import { labelRepoLinks } from '../src/html.ts';
import { favicon, touchIcon } from '../src/logo.ts';
import { docsPage, markdownPath, notFoundPage } from '../src/pages/docs.ts';
import { landingPage } from '../src/pages/landing.ts';
import { checkCoverage, checkSite } from './check.ts';
import { loadDocs, metaDescription, searchIndex } from './docs.ts';
import { hostingFiles } from './hosting.ts';
import { ogSvg } from './og.ts';
import { ico, renderPng } from './raster.ts';

const site = join(import.meta.dirname, '..');
const root = join(site, '..');
const dist = join(site, 'dist');
const require = createRequire(import.meta.url);

const docs = loadDocs(root);
const files = new Map<string, string | Uint8Array>();

files.set('index.html', landingPage());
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
files.set('og-card.png', renderPng(svg, 1200));
files.set('favicon.svg', favicon);
files.set('favicon.ico', ico(renderPng(favicon, 32), 32));
files.set('apple-touch-icon.png', renderPng(touchIcon, 180));
for (const [path, body] of hostingFiles(['/', ...docs.map((doc) => doc.path)])) files.set(path, body);

const fonts = {
  'space-grotesk.woff2': '@fontsource-variable/space-grotesk/files/space-grotesk-latin-wght-normal.woff2',
  'space-grotesk-license.txt': '@fontsource-variable/space-grotesk/LICENSE',
  'plex-mono-500.woff2': '@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-500-normal.woff2',
  'plex-mono-700.woff2': '@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-700-normal.woff2',
  'plex-mono-license.txt': '@fontsource/ibm-plex-mono/LICENSE',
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
