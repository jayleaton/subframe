import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { brand, header, url } from '../brand.ts';
import { languages, scaffoldCommand } from '../data/languages.ts';
import { heapAllocations, plantedFaults } from '../data/receipts.ts';
import { each, esc } from '../html.ts';
import { page, siteFooter, siteHeader } from './layout.ts';

const explainer = readFileSync(join(import.meta.dirname, '../assets/subframe-hero-explainer.svg'), 'utf8');

/** The rule across the top of a section: its number and name, and what it documents. */
const line = (number: string, name: string, subject: string) =>
  `<div class="line"><span>${number} &nbsp; / &nbsp; ${name}</span><span>${esc(subject)}</span></div>`;

const hero = () => `<section class="wrap hero">
<div>
<p class="label">0.x pre-freeze &nbsp;/&nbsp; Rust serving shell &nbsp;/&nbsp; C11 ABI v1.0-candidate</p>
<h1>${brand.headline.map(esc).join('<br> ')}</h1>
<p class="intro">Write your model’s <code>step()</code> function behind a <code>v1.0-candidate</code> C11 ABI. ${esc(brand.name)} handles batching, Hugging Face tokenization, Jinja chat templates and SSE streaming over an OpenAI-compatible text API.</p>
<div class="starter">
<div class="langs"><div role="group" aria-label="Starter language">${each(
  languages,
  (language, index) =>
    `<button type="button" data-lang="${esc(scaffoldCommand(language))}" aria-pressed="${index === 0}">${esc(language.label)}</button>`,
)}</div><a class="link" href="${url('/docs/guide/getting-started/')}">Get started ↗</a></div>
<div class="command"><code data-command aria-live="polite">${esc(languages[0] ? scaffoldCommand(languages[0]) : '')}</code><button class="key" type="button" data-copy aria-live="polite">Copy</button></div>
</div>
</div>
<figure><div class="plate">${explainer}</div>
<figcaption class="caption"><span>Fig. 01 &nbsp; / &nbsp; Model assembly</span><button type="button" data-pause>Ⅱ &nbsp; Pause</button></figcaption></figure>
</section>`;

const parts = [
  {
    name: 'Transport',
    text: 'The Rust shell serves text HTTP/SSE with Hugging Face tokenizers and minijinja chat templates, failing closed (HTTP 400) on unsupported multimodal or schema inputs.',
  },
  {
    name: 'Scheduler',
    text: 'Continuous batching keeps slots busy. Speculative decoding and prefix caching share the same serving loop. Multi-rank launch and HTTP vision are planned for v1.1.',
  },
  { name: 'GPU', text: 'Opt into CUDA, HIP or Metal primitives, or bring your own kernels.' },
];

const architecture = () => `<section class="wrap" id="architecture">
${line('01', 'Architecture', `${header} (v1.0-candidate)`)}
<div class="spread">
<div><h2>You write<br> <code>step()</code></h2><p>One call takes a whole batch. Your core owns weights, forward pass, quantization and KV state. Starter templates in C, C++, Rust and Zig are CI-verified; any language with C11 FFI can target the same pre-freeze ABI.</p><a class="link ruled" href="${url('/docs/agent/abi-contract/')}">Read the ABI contract ↗</a></div>
<div>${each(parts, (part, index) => `<div class="spec"><h3>01.${'abc'[index]} &nbsp; ${part.name}</h3><p>${part.text}</p></div>`)}</div>
</div></section>`;

const receipts = () => `<section class="proof" id="receipts"><div class="wrap">
${line('02', 'Receipts', 'Verification harness')}
<h2 class="sr">Receipts</h2>
<div class="spread">
<div><strong>${heapAllocations.value}</strong><h3>Heap allocations per tick</h3><p>Measured on steady-state scheduler decode and verify ticks. Excludes request setup, teardown, HTTP and your core.</p><a class="link ruled" href="${url('/docs/agent/request-lifecycle/')}">Measurement scope ↗</a></div>
<div><strong>${plantedFaults.value}</strong><h3>Gates caught their planted faults</h3><p>Each gate gets a deliberately broken response from a stand-in server. If a gate lets its fault through, the harness fails the build.</p><a class="link ruled" href="${url('/docs/guide/verification-and-benchmarking/')}">Run verification ↗</a></div>
</div></div></section>`;

export const landingPage = () =>
  page({
    title: `${brand.name}: the ${brand.kind}`,
    description: brand.description,
    path: '/',
    bodyClass: 'is-landing',
    body: `${siteHeader({ docs: false })}
<main id="main">
${hero()}
${architecture()}
${receipts()}
</main>
${siteFooter({ docs: false })}`,
  });
