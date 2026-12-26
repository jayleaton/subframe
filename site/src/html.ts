export const esc = (text: string) =>
  text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

const lock =
  '<svg class="lock" viewBox="0 0 12 14" aria-hidden="true"><path d="M3 6V4a3 3 0 0 1 6 0v2" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M1 6h10v7H1z" fill="currentColor"/></svg><span class="sr"> (private repository)</span>';

/** Mark every link into the repo, wherever it came from, so nobody without access is surprised by a 404. */
export const labelRepoLinks = (html: string, repoUrl: string) =>
  html.replace(/(<a [^>]*href="([^"]*)"[^>]*>)([\s\S]*?)<\/a>/g, (link, open, href, content) =>
    href.startsWith(repoUrl) ? `${open}${content}${lock}</a>` : link,
  );

export const each = <T>(items: readonly T[], render: (item: T, index: number) => string) =>
  items.map(render).join('');
