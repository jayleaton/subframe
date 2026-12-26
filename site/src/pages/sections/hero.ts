import { codeBlock } from '../../../scripts/highlight.ts';
import type { Snippets } from '../../../scripts/snippets.ts';
import { brand, header, repoName, url } from '../../brand.ts';
import { languages } from '../../data/languages.ts';
import { each, esc } from '../../html.ts';
import { abiLabel, cutLine, landingTag } from '../sheet.ts';

/** Tabs that stay in sync across the page: every group shows the same language. */
export const languageTabs = (group: string, label: string) =>
  `<div class="tabs" role="tablist" aria-label="${label}">${each(
    languages,
    (language, index) =>
      `<button type="button" role="tab" id="${group}-tab-${language.id}" aria-controls="${group}-${language.id}" aria-selected="${index === 0}" tabindex="${index === 0 ? 0 : -1}" data-tab="${language.id}" data-sync="language">${esc(language.label)}</button>`,
  )}</div>`;

/** The four parts of the framework, each linked to its section. */
const chassis = [
  { section: 'boundary', name: 'Serving shell', what: 'Rust, HTTP and SSE' },
  { section: 'boundary', name: 'step() ABI', what: 'Zero-overhead C11 header' },
  { section: 'primitives', name: 'GPU primitives', what: 'Opt-in CUDA, HIP, Metal' },
  { section: 'gates', name: 'Verification harness', what: 'Gates with planted faults' },
];

const layers = {
  chassis: ['HTTP / SSE', 'Continuous batching', 'Speculative decode', 'KV prefix cache', 'Metrics'],
  core: ['Forward pass', 'Custom kernels', 'Quantization', 'CUDA · HIP · Metal · CPU'],
};

const layer = (zone: 'shell' | 'core', name: string, languages: string, parts: string[]) =>
  `<div class="zone ${zone}"><p class="layer"><b>${esc(name)}</b><span>${esc(languages)}</span></p><ul>${each(parts, (part) => `<li>${esc(part)}</li>`)}</ul></div>`;

/** The whole product in one drawing: our layer, the line, your layer. */
const schematic = () => `<figure class="schematic drawn" aria-label="How ${esc(brand.name)} and your model core fit together">
${layer('shell', `${brand.name} chassis`, 'Rust', layers.chassis)}
<div class="seam"><div class="cut"><code>${esc(header)}</code><span>C11 ABI v${brand.abiVersion}</span></div>
<p><b>One batched <code>step()</code> call</b><span>0 heap allocs per scheduler tick</span></p></div>
${layer('core', 'Your model core', 'C / C++ / Rust / Zig', layers.core)}
</figure>`;

export function hero(snippets: Snippets): string {
  const command = `git clone ${brand.repoUrl}\ncd ${repoName} && cargo build --bin ${brand.cli}`;
  return `<section class="hero">
<div class="hero-shell sheet"><div class="wrap">
${landingTag('ELEVATION', `SCALE 1:1 · ${abiLabel}`)}
<div class="hero-grid">
<div>
<p class="kind">The ${esc(brand.kind)}</p>
<h1><span>We wrote the server.</span> <span class="sr">You write step().</span></h1>
<p class="lead">${esc(brand.name)} is the chassis for building and shipping your own inference engine. OpenAI-compatible HTTP, continuous batching, speculative decoding and prefix caching are done, in Rust.</p>
<p class="actions"><a class="button" href="#quickstart">Serve a core in 60 seconds</a><a class="button quiet" href="${url('/docs/')}">Read the docs</a></p>
</div>
${schematic()}
</div>
<ul class="chassis" aria-label="Parts of the framework">${each(chassis, (part) => `<li><a href="#${part.section}"><b>${esc(part.name)}</b><span>${esc(part.what)}</span></a></li>`)}</ul>
</div></div>
${cutLine()}
<div class="hero-core sheet"><div class="wrap"><div class="hero-grid">
<div>
<p class="h1 outlined" aria-hidden="true">You write step().</p>
<p class="lead">Your kernels, your quantization, your KV layout, in the language you like. Export one C symbol and nothing sits between you and the hardware.</p>
${codeBlock(command, 'sh')}
${brand.repoPrivate ? '<p class="access">The repository is private for now, so cloning needs access.</p>' : ''}
</div>
<div class="hero-code">
${languageTabs('core', 'Core language')}
${each(languages, (language, index) => {
    const snippet = snippets.cores[language.id];
    if (!snippet) throw new Error(`no snippet for ${language.id}`);
    return `<div role="tabpanel" id="core-${language.id}" aria-labelledby="core-tab-${language.id}"${index ? ' hidden' : ''}>${codeBlock(snippet.code, snippet.language, `Shortened from ${snippet.file}`)}</div>`;
  })}
</div>
</div></div></div>
</section>`;
}
