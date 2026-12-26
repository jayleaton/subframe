import { codeBlock } from '../../../scripts/highlight.ts';
import type { Snippets } from '../../../scripts/snippets.ts';
import { brand, manifest, sourceUrl, url } from '../../brand.ts';
import { pluginManifest } from '../../data/languages.ts';
import { each, esc } from '../../html.ts';
import { landingTag } from '../sheet.ts';

export function modes(snippets: Snippets): string {
  const tab = (id: string, label: string, selected: boolean) =>
    `<button type="button" role="tab" id="run-tab-${id}" aria-controls="run-${id}" aria-selected="${selected}" tabindex="${selected ? 0 : -1}" data-tab="${id}">${label}</button>`;
  return `<section class="sheet wash" id="modes"><div class="wrap">
${landingTag('ASSEMBLY', 'TWO WAYS TO FIT')}
<div class="split">
<div class="section-head"><h2>Load it as a plugin, or link it in</h2>
<p>The same server both ways, with the same endpoints.</p>
<div class="tabs stacked" role="tablist" aria-label="How to run it">${tab('plugin', '<b>Plugin mode</b><span>Any language. Build a shared library, describe it in a manifest, run the CLI.</span>', true)}${tab('library', '<b>Rust library mode</b><span>Link the core statically and ship one binary. No dlopen.</span>', false)}</div></div>
<div>
<div role="tabpanel" id="run-plugin" aria-labelledby="run-tab-plugin">${codeBlock(pluginManifest, 'toml', manifest)}${codeBlock(`${brand.cli} serve`, 'sh')}</div>
<div role="tabpanel" id="run-library" aria-labelledby="run-tab-library" hidden>${codeBlock(snippets.libraryMode, 'rust', 'main.rs')}<p class="note"><a href="${url('/docs/guide/rust-embedding/')}">Embedding guide</a></p></div>
</div>
</div></div></section>`;
}

const backends = [
  { dir: 'common', name: 'Any backend', items: ['Scratch arena', 'Weight mmap', 'Pinned ring', 'Bucket dispatch table', 'Phase timer'] },
  { dir: 'cuda', name: 'CUDA', items: ['Runtime driver loader', 'Capability map', 'Graph cache', 'Dependent launch macros', 'Peer and ring comms'] },
  { dir: 'hip', name: 'HIP', items: ['Capability map', 'Frame graph cache', 'WMMA weight repack'] },
  { dir: 'metal', name: 'Metal', items: ['Capability map', 'Residency tracker', 'Command buffer ring'] },
];

export const primitives = () => `<section class="sheet" id="primitives"><div class="wrap">
${landingTag('PARTS', 'OPT-IN · primitives/')}
<div class="section-head"><h2>Borrow a part, or don't</h2>
<p>The framework never puts itself between you and a kernel. These are small C headers for the pieces every core ends up rewriting. Take one, take none. They all compile on a machine with no GPU SDK installed.</p></div>
<div class="backends">${each(backends, (backend) => `<div><h3><a href="${sourceUrl(`primitives/${backend.dir}`)}">${esc(backend.name)}</a></h3><ul>${each(backend.items, (item) => `<li>${esc(item)}</li>`)}</ul></div>`)}</div>
<p class="note"><a href="${url('/docs/guide/primitives/')}">Primitives guide</a> or <a href="${url('/docs/agent/extensibility-recipes/')}">add a backend, gate or language</a></p>
</div></section>`;
