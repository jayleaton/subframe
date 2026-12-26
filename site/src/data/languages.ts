import { brand } from '../brand.ts';

const { cli } = brand;

export interface Language {
  id: string;
  label: string;
  build: string;
  library: string;
}

export const languages: Language[] = [
  { id: 'c', label: 'C11', build: 'make', library: './libmy_core.so' },
  { id: 'cpp', label: 'C++17', build: 'make', library: './libmy_core.so' },
  { id: 'rust', label: 'Rust', build: 'cargo build', library: 'target/debug/libmy_core.so' },
  { id: 'zig', label: 'Zig', build: 'zig build', library: 'zig-out/lib/libmy_core.so' },
  { id: 'any', label: 'Any C ABI', build: '', library: './libmy_core.so' },
];

/** Vocabulary size of every starter template. The build checks it against their source. */
export const STARTER_VOCAB = 32768;

/** The manifest the Zig starter is created with. */
export const pluginManifest = `[project]
name = "my-core"
language = "zig"
backend = "cpu"

[core]
library = "zig-out/lib/libmy_core.so"
model = "mock/weights"
device = 0
spec_mode = "auto"

[serve]
host = "127.0.0.1"
port = 8080
max_batch_size = 16
max_context_tokens = 4096`;

export interface Step {
  title: string;
  command: string;
  output: string;
}

/**
 * Commands and the output they printed when run against each starter template.
 * `npm run check:scaffolds` runs them again on fresh scaffolds and fails on any difference.
 */
export function quickstart(language: Language, anyBuild: Record<string, string>): Step[] {
  const any = language.id === 'any';
  const core = any ? ` --core ${language.library}` : '';
  const abiOk = `abi v1.0: ok (core=${language.library}, backend=cpu_mock, model=my-core, vocab=${STARTER_VOCAB}, slots=4)`;
  const first: Step[] = any
    ? [
        {
          title: 'Build a shared library',
          command: `# Go\n${anyBuild['go']}\n# Swift\n${anyBuild['swift']}\n# Mojo\n${anyBuild['mojo']}`,
          output: '',
        },
      ]
    : [
        {
          title: 'Scaffold and build',
          command: `${cli} new my-core --lang ${language.id}\ncd my-core && ${language.build}`,
          output: `created ${brand.name} ${language.id} core \`my-core\` at my-core`,
        },
      ];
  return [
    ...first,
    { title: 'Check the contract', command: `${cli} check-abi${core}`, output: abiOk },
    {
      title: 'Time the hot path',
      command: `${cli} bench-decode${core} --steps 64 --profile`,
      output: '',
    },
    {
      title: 'Serve it',
      command: `${cli} serve${core} --port 8080`,
      output: `${cli} serve listening on http://127.0.0.1:8080 (backend=cpu_mock, model=my-core, spec_mode=auto, drafter=none, allow_reload=false)`,
    },
  ];
}
