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

export interface Step {
  title: string;
  command: string;
  output: string;
}

/** Commands and the output they printed when run against each starter template. */
export function quickstart(language: Language, anyBuild: Record<string, string>): Step[] {
  const any = language.id === 'any';
  const core = any ? ` --core ${language.library}` : '';
  const abiOk = `abi v1.0: ok (core=${language.library}, backend=cpu_mock, model=my-core, vocab=32000, slots=4)`;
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
