/**
 * The only file to edit when the product gets its final name.
 *
 * Display rename: change `name` (and `repoUrl`, `siteUrl`). Every command, symbol and file name
 * on the site stays valid, because the binaries have not changed.
 * Identifier rename: change `cli`, `crate` or `symbol` only in the release where the binary,
 * crates or C ABI change too. Otherwise the site prints commands that do not exist.
 *
 * Pages read `brand` directly. Text synced from the repo (docs, skills, llms.txt, code
 * excerpts) is rewritten from `sourceNames` to `brand` at build time, so the site can be
 * renamed before or after the repo is.
 */
export const brand = {
  name: 'LmFrame',
  cli: 'lmf',
  crate: 'lmframe',
  /** C ABI prefix: `lmf_core_export_v1`, `LMF_OK`, `LmfStepInput`. */
  symbol: 'lmf',
  tagline: 'We wrote the server. You write step().',
  description:
    'Write a model core in any language behind one C11 header. Get an OpenAI-compatible Rust server, continuous batching, speculative decoding, prefix caching and verification gates.',
  repoUrl: 'https://github.com/jayleaton/recipe-kit',
  /** While true, every repo link is marked as needing access. Set to false when the repo opens. */
  repoPrivate: true,
  /**
   * TODO(pre-deploy): `https://example.com` is a placeholder. Set the real origin before the first
   * deploy: canonical links, Open Graph images, robots.txt and the sitemap are all built from it.
   *
   * Where the site is served. A path here (https://host/project) becomes the base path.
   */
  siteUrl: 'https://example.com',
  license: 'Apache-2.0',
};

/** Names currently used in the repo's own files. */
export const sourceNames = {
  name: 'LmFrame',
  cli: 'lmf',
  crate: 'lmframe',
  symbol: 'lmf',
  repo: 'recipe-kit',
};

const capitalize = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

export const siteUrlIsPlaceholder = new URL(brand.siteUrl).hostname === 'example.com';
export const repoName = brand.repoUrl.split('/').pop() ?? '';
export const header = `${brand.crate}_core.h`;
export const manifest = `${brand.crate}.toml`;
export const exportSymbol = `${brand.symbol}_core_export_v1`;
export const macro = (suffix: string) => `${brand.symbol.toUpperCase()}_${suffix}`;
export const ctype = (suffix: string) => `${capitalize(brand.symbol)}${suffix}`;

export const basePath = new URL(brand.siteUrl).pathname.replace(/\/$/, '');
/** Root-relative URL for a site path such as `/docs/`. */
export const url = (path: string) => `${basePath}${path}`;
export const absoluteUrl = (path: string) => `${new URL(brand.siteUrl).origin}${url(path)}`;
export const sourceUrl = (path: string) =>
  path ? `${brand.repoUrl}/${/\.\w+$|LICENSE$/.test(path) ? 'blob' : 'tree'}/main/${path}` : brand.repoUrl;

export const commitUrl = (revision: string) => `${brand.repoUrl}/commit/${revision}`;

const s = sourceNames;
const rules: [pattern: string, replacement: string][] = [
  [s.name, brand.name],
  [s.crate.toUpperCase(), brand.crate.toUpperCase()],
  [s.crate, brand.crate],
  [`${s.symbol.toUpperCase()}(?=_)`, brand.symbol.toUpperCase()],
  [`${capitalize(s.symbol)}(?=[A-Z])`, capitalize(brand.symbol)],
  [`${s.symbol}(?=_)`, brand.symbol],
  [`\\b${s.cli}\\b`, brand.cli],
  [`\\b${s.repo}\\b`, repoName],
];
const pattern = new RegExp(rules.map(([source]) => `(${source})`).join('|'), 'g');

/** Rewrite repo names to brand names in text taken from the repo. */
export const rebrand = (text: string) =>
  text.replace(pattern, (match, ...groups) => {
    const index = groups.slice(0, rules.length).findIndex((group) => group !== undefined);
    return rules[index]?.[1] ?? match;
  });
