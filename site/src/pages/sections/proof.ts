import { codeBlock } from '../../../scripts/highlight.ts';
import { brand, url } from '../../brand.ts';
import { gates, gatesSource, zeroAlloc, zeroAllocSource } from '../../data/receipts.ts';
import { each, esc } from '../../html.ts';
import { recorded } from '../recorded.ts';
import { landingTag } from '../sheet.ts';

export const zeroes = () => `<section class="zeroes sheet wash" id="receipts"><div class="wrap">
${landingTag('RECEIPTS', 'MEASURED, NOT ESTIMATED')}
<h2>Heap allocations per steady-state scheduler tick</h2>
<dl>${each(zeroAlloc, (row) => `<div><dt>${esc(row.label)}</dt><dd>0</dd></div>`)}</dl>
<div class="zeroes-foot"><p>Counted by a test with a counting allocator, not estimated. It covers decode and verify ticks on the engine thread. Admitting and finishing requests, HTTP handling and the inside of your <code>step()</code> are outside the count. <a href="${url('/docs/agent/request-lifecycle/')}">Exact scope</a></p>
<div>${codeBlock(zeroAllocSource.command, 'sh')}<p class="recorded">${recorded(zeroAllocSource, { command: false })}</p></div></div>
</div></section>`;

export const faults = () => `<section class="sheet" id="gates"><div class="wrap">
${landingTag('GATES', `${gates.length} CHECKS, ${gates.length} PLANTED FAULTS`)}
<div class="section-head"><h2>Tests that have been caught failing</h2>
<p>A check that cannot fail tells you nothing. Every gate ships with a fault planted for it to find, and the build breaks if the gate misses it. Go on, plant them.</p></div>
<div class="faults drawn" data-faults>
<div class="faults-bar"><button type="button" class="switch" role="switch" aria-checked="false" data-faults-toggle><span class="switch-track"></span>Plant the faults</button><output data-faults-count>${gates.length} of ${gates.length} gates pass</output></div>
<ul>${each(
    gates,
    (gate, index) => `<li style="--i:${index}"><b class="verdict"><span class="when-clean">PASS</span><span class="when-planted">FAIL</span></b><div><h3>${esc(gate.name)}</h3><p>${esc(gate.proves)}</p></div><code><span class="when-clean">${esc(gate.clean)}</span><span class="when-planted">${esc(gate.planted)}</span></code></li>`,
  )}</ul></div>
<p class="note">Recorded from the harness checking itself against a stand-in server. Point <code>${brand.cli} gate</code> at your own server for a real receipt. <code>${brand.cli} kl-eval</code> compares your logits with a reference in float64; a core measured against itself scores exactly <code>0.0</code>. <a href="${url('/docs/guide/verification-and-benchmarking/')}">Verification guide</a></p>
<p class="note recorded">${recorded(gatesSource, { command: true })}</p>
</div></section>`;
