import { brand } from '../brand.ts';

const { cli } = brand;

export interface Language {
  id: string;
  label: string;
  build: string;
  library: string;
}

export const languages: Language[] = [
  { id: 'rust', label: 'Rust', build: 'cargo build', library: 'target/debug/libmy_core.so' },
  { id: 'c', label: 'C', build: 'make', library: './libmy_core.so' },
  { id: 'cpp', label: 'C++', build: 'make', library: './libmy_core.so' },
  { id: 'zig', label: 'Zig', build: 'zig build', library: 'zig-out/lib/libmy_core.so' },
];

/** The command in the hero. `npm run check:scaffolds` runs it for every language. */
export const scaffoldCommand = (language: Language) => `${cli} new my-core --lang ${language.id}`;

export interface Step {
  command: string;
  output: string;
}

/** The path from that command to a running server, with the output each step printed when recorded. */
export const quickstart = (language: Language) => ({
  create: {
    command: `${scaffoldCommand(language)}\ncd my-core && ${language.build}`,
    output: `created ${brand.name} ${language.id} core \`my-core\` at my-core`,
  },
  contract: {
    command: `${cli} check-abi`,
    output: `abi v1.0: ok (core=${language.library}, backend=cpu_mock, model=my-core, vocab=32768, slots=4)`,
  },
  bench: { command: `${cli} bench-decode --steps 64 --profile`, output: '' },
  serve: {
    command: `${cli} serve --port 8080`,
    output: `${cli} serve listening on http://127.0.0.1:8080 (backend=cpu_mock, model=my-core, spec_mode=auto, drafter=none, allow_reload=false)`,
  },
}) satisfies Record<string, Step>;
