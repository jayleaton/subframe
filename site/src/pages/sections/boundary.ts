import { ctype, macro, url } from '../../brand.ts';
import { each, esc } from '../../html.ts';
import { abiLabel, cutLine, landingTag } from '../sheet.ts';

interface Part {
  id: string;
  name: string;
  detail: string;
}

const shell: Part[] = [
  { id: 'http', name: 'HTTP and SSE', detail: 'An Axum server with OpenAI-compatible completions and chat, streaming, and tool calls.' },
  { id: 'tokenizer', name: 'Tokenizer', detail: 'Hugging Face tokenizers and chat templates, loaded from your model directory.' },
  { id: 'scheduler', name: 'Scheduler', detail: 'Continuous batching on one dedicated engine thread, so your core never needs a lock for slot state.' },
  { id: 'speculation', name: 'Speculation', detail: 'Drafts from an external drafter, from native MTP, or copied from the context. It proposes; your core verifies.' },
  { id: 'prefix', name: 'Prefix cache', detail: 'Finds shared prompt prefixes and asks your core to clone the slot instead of prefilling again.' },
  { id: 'metrics', name: 'Metrics', detail: 'Prometheus counters and latency histograms, on /metrics from the first request.' },
];

const core: Part[] = [
  { id: 'forward', name: 'Forward pass', detail: 'The whole batch arrives in one call. No per-operator dispatch, no op registry, no graph format to fit into.' },
  { id: 'kernels', name: 'Kernels', detail: 'CUDA, HIP, Metal or plain CPU code. Call whatever you want from inside step().' },
  { id: 'quant', name: 'Quantization', detail: 'Your weight format is yours. The server hands you a directory and you load it.' },
  { id: 'state', name: 'KV and state', detail: 'Paged KV, recurrent state or something new. The scheduler only ever sees an opaque slot number.' },
  { id: 'graphs', name: 'Graph capture', detail: 'Capture and replay device graphs however suits the hardware. One batched call per step makes that practical.' },
];

interface Mode {
  id: string;
  label: string;
  constant: string;
  summary: string;
  input: string[][];
  output: string[][];
}

const stepModes: Mode[] = [
  {
    id: 'prefill',
    label: 'Prefill',
    constant: macro('STEP_PREFILL'),
    summary: 'Prompts of different lengths go down together. One next token per slot comes back.',
    input: [['The', 'sky', 'is'], ['Write', 'a', 'haiku', 'about', 'C']],
    output: [['blue'], ['Pointers']],
  },
  {
    id: 'decode',
    label: 'Decode',
    constant: macro('STEP_DECODE'),
    summary: 'One token per slot goes down. One token per slot comes back.',
    input: [['blue'], ['Pointers']],
    output: [['today'], ['drift']],
  },
  {
    id: 'verify',
    label: 'Verify drafts',
    constant: macro('STEP_VERIFY_REPLAY'),
    summary: 'Guessed tokens go down with the last real one. Your core answers for every position, and the scheduler keeps the run that matched.',
    input: [['today', '~and', '~very', '~hot'], ['drift', '~like']],
    output: [['and', 'very', 'clear', 'skies'], ['like', 'snow']],
  },
];

const cells = (rows: string[][]) =>
  each(rows, (row, slot) => `<div class="lane"><b>slot ${slot}</b>${each(row, (token) => (token.startsWith('~') ? `<i class="draft">${token.slice(1)}</i>` : `<i>${token}</i>`))}</div>`);

const parts = (list: Part[], owner: string) =>
  each(list, (part) => `<button type="button" class="part" data-part="${owner}" data-detail="${esc(part.detail)}" aria-pressed="false">${esc(part.name)}</button>`);

export function boundary(): string {
  return `<section class="sheet" id="boundary"><div class="wrap">
${landingTag('ARCH', `SCALE 1:1 · ${abiLabel}`)}
<div class="section-head"><h2>One line. Everything above it is done.</h2>
<p>A framework for engines needs one clear seam. Here the serving shell and your model meet at a single batched call. Pick a part to see who does what, or switch the call to see what crosses the line.</p></div>
<div class="diagram drawn" data-diagram>
<div class="zone shell"><h3>The server owns</h3><div class="parts">${parts(shell, 'shell')}</div><p class="part-detail" data-detail-for="shell" aria-live="polite">${esc(shell[2]?.detail ?? '')}</p></div>
${cutLine()}
<div class="crossing">
<div class="tabs" role="tablist" aria-label="Step mode">${each(stepModes, (mode, index) => `<button type="button" role="tab" id="mode-tab-${mode.id}" aria-controls="mode-${mode.id}" aria-selected="${index === 1}" tabindex="${index === 1 ? 0 : -1}" data-tab="${mode.id}">${mode.label}</button>`)}</div>
${each(
    stepModes,
    (mode, index) => `<div role="tabpanel" id="mode-${mode.id}" aria-labelledby="mode-tab-${mode.id}"${index === 1 ? '' : ' hidden'}>
<div class="flow"><div class="flow-in"><h4><svg viewBox="0 0 12 24" aria-hidden="true"><path d="M6 0v21M1 16l5 6 5-6"/></svg>${esc(ctype('StepInput'))}</h4>${cells(mode.input)}</div>
<code class="call">step(${esc(mode.constant)})</code>
<div class="flow-out"><h4><svg viewBox="0 0 12 24" aria-hidden="true"><path d="M6 24V3M1 8l5-6 5 6"/></svg>${esc(ctype('StepOutput'))}</h4>${cells(mode.output)}</div></div>
<p>${esc(mode.summary)}</p></div>`,
  )}
</div>
<div class="zone core"><h3>You own</h3><div class="parts">${parts(core, 'core')}</div><p class="part-detail" data-detail-for="core" aria-live="polite">${esc(core[0]?.detail ?? '')}</p></div>
</div>
<p class="note">The header needs only <code>stddef.h</code> and <code>stdint.h</code>. <a href="${url('/docs/agent/abi-contract/')}">Read the full contract</a>.</p>
</div></section>`;
}
