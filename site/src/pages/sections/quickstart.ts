import { codeBlock } from '../../../scripts/highlight.ts';
import type { Snippets } from '../../../scripts/snippets.ts';
import { url } from '../../brand.ts';
import { languages, quickstart } from '../../data/languages.ts';
import { each, esc } from '../../html.ts';
import { landingTag } from '../sheet.ts';
import { languageTabs } from './hero.ts';

export function quickstartSection(snippets: Snippets): string {
  return `<section class="sheet wash" id="quickstart"><div class="wrap">
${landingTag('SETUP', languages.map((language) => language.label).join(' / '))}
<div class="section-head"><h2>From nothing to a streaming endpoint</h2>
<p>You need Rust and your language's compiler. Clone and build as above, put <code>target/debug</code> on your <code>PATH</code>, and go.</p></div>
${languageTabs('quick', 'Quickstart language')}
${each(
    languages,
    (language, index) => `<div role="tabpanel" id="quick-${language.id}" aria-labelledby="quick-tab-${language.id}"${index ? ' hidden' : ''}>
<ol class="steps">${each(
      quickstart(language, snippets.anyBuild),
      (step) =>
        `<li><h3>${esc(step.title)}</h3>${codeBlock(step.command, 'sh')}${step.output ? `<p class="output">${esc(step.output)}</p>` : ''}</li>`,
    )}</ol></div>`,
  )}
<p class="note">The starter core replies with your last token plus one, so its speed means nothing. It is there so the server works before your model does. <a href="${url('/docs/guide/writing-a-core/')}">Put a real model in it</a>.</p>
</div></section>`;
}
