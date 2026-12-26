import { absoluteUrl, brand, url } from '../brand.ts';
import { esc } from '../html.ts';
import { logo } from '../logo.ts';
import { abiLabel } from './sheet.ts';

const mark = logo('class="mark" aria-hidden="true"');

interface PageOptions {
  title: string;
  description: string;
  path: string;
  body: string;
  bodyClass: string;
  /** False keeps the page out of search engines. */
  index?: boolean;
}

const themeScript = `try{const t=localStorage.getItem('theme');if(t)document.documentElement.dataset.theme=t}catch{}`;

export function page({ title, description, path, body, bodyClass, index = true }: PageOptions): string {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${esc(title)}</title>
<meta name="description" content="${esc(description)}">
${index ? `<link rel="canonical" href="${absoluteUrl(path)}">` : '<meta name="robots" content="noindex">'}
<meta property="og:type" content="website">
<meta property="og:site_name" content="${esc(brand.name)}">
<meta property="og:title" content="${esc(title)}">
<meta property="og:description" content="${esc(description)}">
<meta property="og:url" content="${absoluteUrl(path)}">
<meta property="og:image" content="${absoluteUrl('/og-card.png')}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="${esc(`${brand.name}: ${brand.headline}. You write step().`)}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="${esc(title)}">
<meta name="twitter:description" content="${esc(description)}">
<meta name="twitter:image" content="${absoluteUrl('/og-card.png')}">
<meta name="theme-color" content="#f5f8fc" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#0b1c36" media="(prefers-color-scheme: dark)">
<link rel="icon" href="${url('/favicon.ico')}" sizes="32x32">
<link rel="icon" href="${url('/favicon.svg')}" type="image/svg+xml">
<link rel="apple-touch-icon" href="${url('/apple-touch-icon.png')}">
<link rel="preload" href="${url('/fonts/archivo.woff2')}" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="${url('/site.css')}">
<script>${themeScript}</script>
<script type="module" src="${url('/site.js')}"></script>
</head>
<body class="${bodyClass}" data-search="${url('/search.json')}">
<a class="skip" href="#main">Skip to content</a>
${body}
<dialog class="search" id="search" aria-label="Search the docs">
<form method="dialog" class="search-bar"><input type="search" id="search-input" placeholder="Search the docs" aria-label="Search the docs" autocomplete="off" spellcheck="false" aria-controls="search-results"><button>Close</button></form>
<p class="search-status" id="search-status" role="status"></p>
<ul class="search-results" id="search-results"></ul>
</dialog>
</body>
</html>
`;
}

export function siteHeader(options: { docs: boolean }): string {
  const links = options.docs
    ? ''
    : `<a class="wide" href="#boundary">How it works</a><a class="wide" href="#receipts">Receipts</a><a class="wide" href="#compare">Compare</a>`;
  return `<header class="site-header"><div class="site-header-in">
<a class="wordmark" href="${url('/')}">${mark}${esc(brand.name)}</a>
<nav aria-label="Site">${links}<a href="${url('/docs/')}"${options.docs ? ' aria-current="true"' : ''}>Docs</a><a class="wide" href="${brand.repoUrl}">GitHub</a></nav>
<button class="search-open" type="button" data-search-open aria-label="Search the docs"><svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="7" cy="7" r="4.5"/><path d="m10.5 10.5 4 4"/></svg><span>Search</span><kbd>/</kbd></button>
<button class="theme" type="button" data-theme-toggle aria-label="Switch between light and dark"><svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6"/><path d="M8 2a6 6 0 0 1 0 12z"/></svg></button>
</div></header>`;
}

export const siteFooter = () => `<footer class="site-footer"><div class="wrap"><div class="title-block drawn">
<div><small>The ${esc(brand.kind)}</small><a class="wordmark" href="${url('/')}">${mark}${esc(brand.name)}</a></div>
<div><small>Interface</small><code>${esc(abiLabel)}</code></div>
<div><small>License</small><span>${esc(brand.license)}</span></div>
<nav aria-label="Footer"><a href="${url('/docs/guide/getting-started/')}">Get started</a><a href="${url('/docs/')}">Docs</a><a href="${url('/llms.txt')}">llms.txt</a><a href="${brand.repoUrl}">GitHub</a></nav>
</div>${brand.repoPrivate ? '\n<p class="access">The GitHub repository is private for now. Links with a lock need access.</p>' : ''}
</div></footer>`;
