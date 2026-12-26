/**
 * Product naming for the pages. Docs, skills and llms.txt come from the repo as they are.
 * `cli` and `crate` name the real binary and crate, so change them only together with the code.
 */
export const brand = {
  name: 'SubFrame',
  cli: 'subframe',
  crate: 'subframe',
  /** What the product is. Used in page titles. */
  kind: 'inference engine framework',
  /** The landing headline, one entry per line. */
  headline: ['The Inference', 'Engine', 'Framework'],
  description:
    'The inference engine framework (0.x pre-freeze): a Rust serving shell, a zero-overhead C11 v1.0-candidate step() ABI, opt-in GPU primitives and verification gates. You write the model core.',
  repoUrl: 'https://github.com/jayleaton/recipe-kit',
  /** While true, every repo link is marked as needing access. Set to false when the repo opens. */
  repoPrivate: true,
  /** Where the site is served. A path here (https://host/project) becomes the base path. */
  siteUrl: 'https://subframe.sh',
};

export const siteHost = new URL(brand.siteUrl).host;
export const header = `${brand.crate}_core.h`;

export const basePath = new URL(brand.siteUrl).pathname.replace(/\/$/, '');
/** Root-relative URL for a site path such as `/docs/`. */
export const url = (path: string) => `${basePath}${path}`;
export const absoluteUrl = (path: string) => `${new URL(brand.siteUrl).origin}${url(path)}`;
export const sourceUrl = (path: string) =>
  path ? `${brand.repoUrl}/${/\.\w+$|LICENSE$/.test(path) ? 'blob' : 'tree'}/main/${path}` : brand.repoUrl;
