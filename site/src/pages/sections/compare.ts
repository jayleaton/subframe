import { brand, sourceUrl, url } from '../../brand.ts';
import { each, esc } from '../../html.ts';
import { abiLabel, cutLine, landingTag } from '../sheet.ts';

const rows: { topic: string; ours: string; python: string; cpp: string }[] = [
  { topic: 'What it is', ours: 'A framework for building engines', python: 'A finished engine you configure', cpp: 'A finished engine you run' },
  {
    topic: 'Who owns the forward pass',
    ours: 'You do, all of it',
    python: "The framework's model classes, with custom kernels as extensions",
    cpp: "The engine's own graph and operators",
  },
  {
    topic: 'Adding an unusual architecture',
    ours: 'Fill in one table of C functions',
    python: "Fit the framework's module and cache interfaces",
    cpp: 'Patch the engine, usually in its own tree',
  },
  { topic: 'Language for your model', ours: 'Anything with a C ABI', python: 'Python, plus native extensions', cpp: 'C or C++' },
  { topic: 'Python in the serving path', ours: 'None', python: 'Yes', cpp: 'Usually none' },
  {
    topic: 'Models that work today',
    ours: `Bring your own. We ship starters and one <a href="${sourceUrl('examples')}">35B MoE CUDA reference core</a>`,
    python: 'The widest choice, often on release day',
    cpp: 'A wide choice, strong on quantized formats',
  },
  { topic: 'Maturity', ours: 'v0.1, new', python: 'Years in production', cpp: 'Years in production' },
  {
    topic: 'Pick it when',
    ours: 'You are writing the kernels',
    python: 'You want a known model served today',
    cpp: 'You want a known model on your own machine',
  },
];

export const compare = () => `<section class="sheet wash" id="compare"><div class="wrap">
${landingTag('SELECTION', 'BY CATEGORY')}
<div class="section-head"><h2>When to use something else</h2>
<p>If you want a popular model running this afternoon, use one of the other two. If you are building the engine itself, you want a framework, and this is one.</p></div>
<div class="compare" tabindex="0" role="region" aria-label="Comparison"><table>
<thead><tr><td></td><th scope="col">${esc(brand.name)}</th><th scope="col">Python serving frameworks</th><th scope="col">Monolithic C++ engines</th></tr></thead>
<tbody>${each(rows, (row) => `<tr><th scope="row">${row.topic}</th><td data-label="${esc(brand.name)}">${row.ours}</td><td data-label="Python serving frameworks">${row.python}</td><td data-label="Monolithic C++ engines">${row.cpp}</td></tr>`)}</tbody></table></div>
<p class="note">These describe each category in general. Individual projects differ.</p>
</div></section>`;

export const closing = () => `<section class="closing"><div class="closing-shell sheet"><div class="wrap">${landingTag('SIGN-OFF', abiLabel)}<h2>The server is done.</h2></div></div>
${cutLine()}
<div class="closing-core sheet"><div class="wrap"><p class="h2 outlined">Your move.</p><p class="actions"><a class="button" href="${url('/docs/guide/getting-started/')}">Write your first core</a><a class="button quiet" href="${brand.repoUrl}">View on GitHub</a></p></div></div></section>`;
