import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { basename, dirname, join, normalize } from 'node:path';
import { Marked } from 'marked';
import { rebrand, sourceUrl, url } from '../src/brand.ts';
import { esc } from '../src/html.ts';
import { codeBlock } from './highlight.ts';

export interface Heading {
  id: string;
  text: string;
  depth: number;
}

export interface DocPage {
  source: string;
  path: string;
  group: string;
  navTitle: string;
  title: string;
  description: string;
  markdown: string;
  html: string;
  headings: Heading[];
  sections: { id: string; heading: string; text: string }[];
}

interface Entry {
  source: string;
  path: string;
  group: string;
}

/** Reading order; new files are appended automatically. */
const GUIDE_ORDER = ['getting-started', 'writing-a-core', 'rust-embedding', 'primitives'];
const REFERENCE_ORDER = [
  'abi-contract',
  'any-language-abi',
  'cli-and-manifest',
  'request-lifecycle',
  'extensibility-recipes',
  'failure-modes',
  'verification',
];

function listEntries(root: string): Entry[] {
  const markdownIn = (dir: string, order: string[]) => {
    const rank = (slug: string) => order.indexOf(slug) + 1 || order.length + 1;
    return readdirSync(join(root, dir))
      .filter((name) => name.endsWith('.md'))
      .map((name) => basename(name, '.md'))
      .sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
  };
  const skills = readdirSync(join(root, 'skills')).filter((name) => existsSync(join(root, 'skills', name, 'SKILL.md')));
  return [
    { source: 'README.md', path: '/docs/', group: 'Start' },
    ...markdownIn('docs/guide', GUIDE_ORDER).map((slug) => ({ source: `docs/guide/${slug}.md`, path: `/docs/guide/${slug}/`, group: 'Guides' })),
    ...markdownIn('docs/agent', REFERENCE_ORDER).map((slug) => ({
      source: `docs/agent/${slug}.md`,
      path: `/docs/agent/${slug}/`,
      group: 'Reference',
    })),
    ...skills.sort().map((name) => ({
      source: `skills/${name}/SKILL.md`,
      path: `/docs/skills/${rebrand(name)}/`,
      group: 'Agent skills',
    })),
    { source: 'llms.txt', path: '/docs/llms/', group: 'Agent skills' },
  ];
}

/** GitHub-compatible heading anchors. */
const slugify = (text: string) =>
  text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s_-]/gu, '')
    .trim()
    .replace(/\s/g, '-');

const plain = (html: string) =>
  html
    .replace(/<[^>]+>/g, '')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&amp;/g, '&');

function parseFrontmatter(text: string): { body: string; fields: Record<string, string> } {
  const match = text.match(/^---\n([\s\S]*?)\n---\n/);
  if (!match) return { body: text, fields: {} };
  const fields: Record<string, string> = {};
  for (const line of (match[1] ?? '').split('\n')) {
    const [, key, value] = line.match(/^(\w+):\s*"?(.*?)"?$/) ?? [];
    if (key) fields[key] = value ?? '';
  }
  return { body: text.slice(match[0].length), fields };
}

const SAFE_PROTOCOLS = new Set(['http:', 'https:', 'mailto:']);

/**
 * Parse as a browser would, so `java\nscript:` and similar spellings are caught too. Entities
 * are refused because the browser decodes them after this check.
 */
function assertSafeUrl(href: string): void {
  if (/&#?\w+;/.test(href)) throw new Error(`character entity in Markdown URL: ${href}`);
  const { protocol } = new URL(href, 'https://site.invalid/');
  if (!SAFE_PROTOCOLS.has(protocol)) throw new Error(`unsafe URL scheme in Markdown: ${href}`);
}

/** Point repo-relative links at site pages when we publish them, and at the repo otherwise. */
function resolveLink(root: string, source: string, href: string, pages: Map<string, string>): string {
  if (/^[a-z][a-z\d+.-]*:/i.test(href)) {
    assertSafeUrl(href);
    return href;
  }
  const [target = '', anchor] = href.split('#');
  const hash = anchor ? `#${rebrand(anchor)}` : '';
  if (!target) return hash;
  const path = normalize(join(dirname(source), target)).replace(/\/$/, '');
  const page = pages.get(path);
  if (page) return `${url(page)}${hash}`;
  if (!existsSync(join(root, path))) throw new Error(`${source}: link to missing file ${href}`);
  return `${sourceUrl(path)}${hash}`;
}

function rewriteMarkdown(root: string, source: string, text: string, pages: Map<string, string>): string {
  return text
    .replace(' (working title)', '')
    .split(/(\]\([^)\s]+\))/)
    .map((part) => {
      const link = part.match(/^\]\(([^)\s]+)\)$/);
      return link ? `](${resolveLink(root, source, link[1] ?? '', pages)})` : rebrand(part);
    })
    .join('');
}

export function render(markdown: string) {
  const headings: Heading[] = [];
  const seen = new Map<string, number>();
  const marked = new Marked({
    renderer: {
      html({ raw }) {
        return esc(raw);
      },
      // Autolinks, titled links and reference links never pass through resolveLink.
      link({ href }) {
        assertSafeUrl(href);
        return false;
      },
      image({ href }) {
        assertSafeUrl(href);
        return false;
      },
      heading({ tokens, depth }) {
        const html = this.parser.parseInline(tokens);
        const text = plain(html);
        const base = slugify(text);
        const count = seen.get(base) ?? 0;
        seen.set(base, count + 1);
        const id = count ? `${base}-${count}` : base;
        headings.push({ id, text, depth });
        if (depth === 1) return `<h1 id="${id}">${html}</h1>`;
        return `<h${depth} id="${id}"><a class="anchor" href="#${id}">${html}</a></h${depth}>`;
      },
      code({ text, lang }) {
        return codeBlock(text, (lang ?? '').trim() || 'text');
      },
      table(token) {
        const cells = (row: typeof token.header, tag: string) =>
          row.map((cell) => `<${tag}>${this.parser.parseInline(cell.tokens)}</${tag}>`).join('');
        const body = token.rows.map((row) => `<tr>${cells(row, 'td')}</tr>`).join('');
        return `<div class="table" tabindex="0" role="region" aria-label="Table"><table><thead><tr>${cells(token.header, 'th')}</tr></thead><tbody>${body}</tbody></table></div>`;
      },
    },
  });
  const html = marked.parse(markdown, { async: false });
  return { html, headings };
}

function splitSections(html: string, title: string) {
  const parts = html.split(/<h[1-4] id="([^"]+)">([\s\S]*?)<\/h[1-4]>/);
  const sections: DocPage['sections'] = [];
  for (let i = 1; i < parts.length; i += 3) {
    const text = plain((parts[i + 2] ?? '').replace(/<button[\s\S]*?<\/button>/g, '').replace(/<\/(p|li|td|th|tr|pre)>/g, ' '));
    sections.push({ id: parts[i] ?? '', heading: plain(parts[i + 1] ?? title), text: text.replace(/\s+/g, ' ').trim() });
  }
  return sections;
}

export function loadDocs(root: string): DocPage[] {
  const entries = listEntries(root);
  const pages = new Map(entries.map((entry) => [entry.source, entry.path]));
  const docs = entries.map((entry) => {
    const { body, fields } = parseFrontmatter(readFileSync(join(root, entry.source), 'utf8'));
    const markdown = rewriteMarkdown(root, entry.source, body, pages);
    const { html, headings } = render(markdown);
    const title = headings.find((heading) => heading.depth === 1)?.text ?? entry.source;
    const firstParagraph = plain(html.match(/<p>([\s\S]*?)<\/p>/)?.[1] ?? '').replace(/\s+/g, ' ');
    const navTitle =
      { 'README.md': 'Overview', 'llms.txt': 'llms.txt' }[entry.source] ??
      (entry.group === 'Agent skills' ? rebrand(basename(dirname(entry.source))) : navLabel(entry.source));
    return {
      ...entry,
      navTitle,
      title,
      description: fields['description'] ? rebrand(fields['description']) : firstParagraph,
      markdown,
      html,
      headings,
      sections: splitSections(html, title),
    };
  });
  return docs;
}

const ACRONYMS: Record<string, string> = { abi: 'ABI', cli: 'CLI' };

function navLabel(source: string): string {
  const words = basename(source, '.md').split('-').map((word) => ACRONYMS[word] ?? word);
  const text = words.join(' ');
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export const searchIndex = (docs: DocPage[]) =>
  docs.flatMap((page) =>
    page.sections.map((section) => ({
      page: page.navTitle,
      group: page.group,
      title: section.heading,
      url: `${url(page.path)}#${section.id}`,
      text: section.text,
    })),
  );

export const metaDescription = (text: string) => (text.length > 200 ? `${text.slice(0, 197).trimEnd()}...` : text);
