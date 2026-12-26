import { brand } from '../brand.ts';

/** Where a recorded number came from: the exact command, and the repo revision it ran at. */
export interface Source {
  command: string;
  revision: string;
  date: string;
}

export interface Gate {
  name: string;
  proves: string;
  clean: string;
  planted: string;
}

export const gatesSource: Source = {
  command: 'PYTHONPATH=testkit/src python3 -m recipe_testkit selftest',
  revision: 'a6aa08e',
  date: '2026-12-26',
};

/** Long lines are trimmed. The cache_parity and long_context digests differ on every run. */
export const gates: Gate[] = [
  {
    name: 'hashes',
    proves: 'Token streams match a recorded run, exactly.',
    clean: '6/6 equal; red with every seed moved',
    planted: '0/6 equal; greedy seed 1234: got 22cd8837c86a, expected 34654d656be0',
  },
  {
    name: 'cache_parity',
    proves: 'A cached prefix answers the same as a cold one.',
    clean: 'resumed == fresh (6d831c6884c7, cached 170 tokens)',
    planted: 'repeat 5b4e95990615 differs from fresh 751ad5c49f48',
  },
  {
    name: 'long_context',
    proves: 'Resuming a long context changes nothing.',
    clean: '256 (9bdccf58fd86)',
    planted: '256: resumed 2aea1daf226f differs from fresh 03d22709b64a',
  },
  {
    name: 'nondeterminism',
    proves: 'Concurrent copies of a prompt agree.',
    clean: '16 copies (up to 15 open at once); one output per mode',
    planted: 'greedy: 2 different outputs over 8 copies',
  },
  {
    name: 'canary',
    proves: 'Basic answers are not garbage.',
    clean: '3/3 probes',
    planted: "0/3 probes; capital: no /\\bParis\\b/ in 'London'",
  },
  {
    name: 'mmlu',
    proves: 'Multiple-choice accuracy clears the bar.',
    clean: '2/2 right (1.000, bar 0.7)',
    planted: '0/2 right (0.000, bar 0.7)',
  },
  {
    name: 'grounded',
    proves: 'It says so when the document has no answer.',
    clean: 'answered 2/2 right, fabricated 0/2',
    planted: "answered 2/2 right, fabricated 2/2; parking: '4,750'",
  },
  {
    name: 'tools',
    proves: 'Tool calls are valid JSON, across a chain.',
    clean: '1/1 chains',
    planted: "0/1 chains; step 0: arguments are not a JSON object: '{not json'",
  },
  {
    name: 'readiness',
    proves: 'Tool calls, prefix cache and cold prefill work.',
    clean: '3/3 checks',
    planted: "1/3 checks; leaked control tokens in content: ['[TOOL_CALLS]']",
  },
  {
    name: 'coding_acceptance',
    proves: 'Many chat sessions keep their own context.',
    clean: '4/4 gates',
    planted: '1/4 gates; session 0 missed needle SLOT0-NEEDLE-7100',
  },
  {
    name: 'kl_eval',
    proves: 'Logits stay close to a reference.',
    clean: 'mean_kl=0.00120 (<= 0.05000), peak_kl=0.01400',
    planted: 'mean_kl 0.25000 > 0.05000; peak_kl 1.85000 > 0.50000',
  },
];

/** Printed `ZERO_ALLOC_SCHEDULER_RECEIPT: plain=0 verify_replay=0 mtp=0 sampled=0`. */
export const zeroAllocSource: Source = {
  command: 'cargo test --offline --locked -p rk-scheduler --test zero_alloc_scheduler -- --nocapture',
  revision: 'a6aa08e',
  date: '2026-12-26',
};

export const zeroAlloc = [
  { key: 'plain', label: 'Plain decode' },
  { key: 'verify_replay', label: 'Speculative verify' },
  { key: 'mtp', label: 'Native MTP' },
  { key: 'sampled', label: 'Seeded sampling' },
];

/**
 * Recorded once, not re-recorded: the numbers are quoted from that run, rounded to two decimals.
 * The core was built with `zig build -Doptimize=ReleaseFast`. `revision` is the tip of main when
 * the CLI it used was built, before the rename, so the commands are given with today's name.
 */
export const dogfood = {
  source: {
    command: `${brand.cli} bench-decode --steps 64 --profile --json`,
    revision: '7521b11',
    date: '2026-12-26',
  } satisfies Source,
  klCommand: `${brand.cli} kl-eval --ref-core zig-out/lib/libtiny_tfm.so --mode decode16 --tokens 64 --top-k 64`,
  tokensPerSecond: '6,284',
  phases: [
    { name: 'embed', us: 0.04 },
    { name: 'attention_gqa', us: 11.29 },
    { name: 'ffn_swiglu', us: 3.87 },
    { name: 'lm_head', us: 129.26 },
  ],
};
