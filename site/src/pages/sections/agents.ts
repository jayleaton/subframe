import { codeBlock } from '../../../scripts/highlight.ts';
import { brand, url } from '../../brand.ts';
import { dogfood } from '../../data/receipts.ts';
import { each, esc } from '../../html.ts';
import { recorded } from '../recorded.ts';
import { landingTag } from '../sheet.ts';

const skills = [
  { name: `${brand.crate}-new-core`, job: 'Scaffold, implement and serve a core' },
  { name: `${brand.crate}-verify`, job: 'Run every check and keep the receipts' },
  { name: `${brand.crate}-primitives`, job: 'Adopt the optional kernel headers' },
  { name: `${brand.crate}-rust-embed`, job: 'Embed the server in a Rust binary' },
];

export function agents(): string {
  const total = dogfood.phases.reduce((sum, phase) => sum + phase.us, 0);
  const prompt = `Read llms.txt, then use the ${brand.crate}-new-core skill to build a model core in Zig. Prove it with ${brand.cli} check-abi and ${brand.cli} gate.`;
  return `<section class="agents sheet" id="agents"><div class="wrap">
${landingTag('FIELD TEST', 'ZIG · CPU · SEEDED WEIGHTS')}
<div class="section-head"><h2>We gave the docs to a coding agent. It wrote a transformer.</h2>
<p>Two layers, in Zig, with rotary embeddings, grouped-query attention and a copy-on-write KV cache. It had never seen the project, and it changed nothing in our repo.</p></div>
<div class="agent-grid">
<dl class="agent-stats">
<div><dt>tokens per second, on a CPU</dt><dd>${dogfood.tokensPerSecond}</dd></div>
<div><dt>gates run and passed: token hashes, cache parity, nondeterminism, KL</dt><dd>4/4</dd></div>
<div><dt>KL divergence against itself</dt><dd>0.0</dd></div>
</dl>
<figure class="phases drawn"><figcaption><code>--profile</code> shows where each token's time goes</figcaption>
${each(dogfood.phases, (phase) => `<div class="phase"><span>${esc(phase.name)}</span><span class="bar"><i style="width:${((phase.us / total) * 100).toFixed(2)}%"></i></span><b>${phase.us.toFixed(2)} µs</b></div>`)}
</figure>
</div>
<p class="note">A toy model: 8.5 MB of seeded random weights, so this shows the contract is learnable, not that the model is good. The agent opened our source once, for a file format the docs had missed. That format is documented now.</p>
<p class="note recorded">${recorded(dogfood.source, { command: true })} KL from <code>${esc(dogfood.klCommand)}</code>. The command had another name then. The C symbols have been renamed since and <code>${brand.cli} check-abi</code> has become stricter, so this core would need updating to run today.</p>
<div class="agent-start"><div><h3>Hand it to yours</h3>${codeBlock(prompt, 'text')}</div>
<ul class="skills">${each(skills, (skill) => `<li><a href="${url(`/docs/skills/${skill.name}/`)}"><b>${esc(skill.name)}</b><span>${esc(skill.job)}</span></a></li>`)}</ul></div>
</div></section>`;
}
