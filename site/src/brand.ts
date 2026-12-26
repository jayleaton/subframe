/**
 * Product naming for the pages. Docs, skills, llms.txt and code excerpts come from the repo as
 * they are. `cli`, `crate` and `symbol` name real binaries, crates and C symbols, so change them
 * only together with the code.
 */
export const brand = {
  name: 'SubFrame',
  cli: 'subframe',
  crate: 'subframe',
  /** C ABI prefix: `sf_core_export_v1`, `SF_OK`, `SfStepInput`. */
  symbol: 'sf',
  /** `SF_ABI_VERSION` in the header. */
  abiVersion: '1.0',
  /** What the product is. Shown above the fold, in page titles and on the share card. */
  kind: 'inference engine framework',
  tagline: 'We wrote the server. You write step().',
  description:
    'The inference engine framework: a Rust serving shell, a zero-overhead C11 step() ABI, opt-in GPU primitives and verification gates. You write the model core.',
  repoUrl: 'https://github.com/jayleaton/recipe-kit',
  /** While true, every repo link is marked as needing access. Set to false when the repo opens. */
  repoPrivate: true,
  /** Where the site is served. A path here (https://host/project) becomes the base path. */
  siteUrl: 'https://subframe.sh',
  license: 'Apache-2.0',
};

const capitalize = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

export const siteHost = new URL(brand.siteUrl).host;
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
