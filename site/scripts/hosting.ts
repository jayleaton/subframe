import { absoluteUrl, siteHost, url } from '../src/brand.ts';

/** Fonts keep their names between builds, so they are cached for a week rather than marked immutable. */
const headers = `${url('/*')}
  X-Content-Type-Options: nosniff
  X-Frame-Options: DENY
  Referrer-Policy: strict-origin-when-cross-origin
${url('/fonts/*')}
  Cache-Control: public, max-age=604800
`;

/** Crawler files, plus what GitHub Pages (CNAME, .nojekyll) and Cloudflare Pages or Netlify (_headers) read. */
export const hostingFiles = (paths: string[]): [string, string][] => [
  ['robots.txt', `User-agent: *\nAllow: /\nSitemap: ${absoluteUrl('/sitemap.xml')}\n`],
  [
    'sitemap.xml',
    `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${paths.map((path) => `<url><loc>${absoluteUrl(path)}</loc></url>`).join('')}</urlset>\n`,
  ],
  ['CNAME', `${siteHost}\n`],
  ['.nojekyll', ''],
  ['_headers', headers],
];
