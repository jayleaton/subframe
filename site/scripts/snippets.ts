import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { ctype, macro, rebrand } from '../src/brand.ts';
import { STARTER_VOCAB } from '../src/data/languages.ts';

/** Repo text is rebranded here and nowhere else, so generated brand names are never rewritten. */
const read = (root: string, path: string) => rebrand(readFileSync(join(root, path), 'utf8'));

function capture(text: string, pattern: RegExp, what: string): string {
  const match = text.match(pattern);
  if (!match) throw new Error(`snippet not found in source: ${what}`);
  return match[1] ?? match[0];
}

const KEEP = /struct_size|sizeof|abi_version|ABI_VERSION|probe_?caps|(core_?create)\b|\bstep\b|core_step/i;
const EMPTY = /\b(NULL|nullptr|null|None)\b/;

/** Shorten a full vtable initializer, and fail the build if the ABI's shape has changed. */
function shortenVtable(source: string, comment: (text: string) => string): string {
  const lines: string[] = [];
  let required = 0;
  let optional = 0;
  const flush = () => {
    if (required) lines.push(`    ${comment(`${required} more required functions`)}`);
    if (optional) lines.push(`    ${comment(`${optional} optional hooks, all null`)}`);
    if ((required && required !== 15) || (optional && optional !== 8)) {
      throw new Error(`vtable shape changed: ${required} required, ${optional} optional elided`);
    }
    required = optional = 0;
  };
  for (const line of source.split('\n')) {
    if (EMPTY.test(line)) optional += 1;
    else if (/^\s+\S/.test(line) && !KEEP.test(line)) required += 1;
    else {
      flush();
      lines.push(line);
    }
  }
  return lines.join('\n');
}

interface TemplateSpec {
  file: string;
  language: string;
  step: RegExp;
  body: string;
  vtable: RegExp;
  exported: RegExp;
  comment: (text: string) => string;
}

const block = (text: string) => `/* ${text} */`;
const line = (text: string) => `// ${text}`;

const ok = macro('OK');

const templates: Record<string, TemplateSpec> = {
  c: {
    file: 'templates/c/src/core.c',
    language: 'c',
    step: /^static \w+ core_step\([^)]*\) \{/m,
    body: `    /* your forward pass */\n    return ${ok};\n}`,
    vtable: /^static const \w+ kCoreVtable[\s\S]*?^\};/m,
    exported: /^const \w+ \*\w+_core_export_v1\(void\) \{[\s\S]*?^\}/m,
    comment: block,
  },
  cpp: {
    file: 'templates/cpp/src/core.cpp',
    language: 'cpp',
    step: /^\w+ core_step\([^)]*\) noexcept \{/m,
    body: `    // your forward pass\n    return ${ok};\n}`,
    vtable: /^const \w+ kCoreVtable[\s\S]*?^\};/m,
    exported: /^extern "C" const \w+[\s\S]*?^\}/m,
    comment: line,
  },
  rust: {
    file: 'templates/rust/src/lib.rs',
    language: 'rust',
    step: /^unsafe extern "C" fn step\([^)]*\) -> i32 \{/m,
    body: `    // your forward pass\n    ${ok}\n}`,
    vtable: /^static CORE_VTABLE_V1[\s\S]*?^\};/m,
    exported: /^#\[unsafe\(no_mangle\)\]\npub extern "C" fn \w+_core_export_v1[\s\S]*?^\}/m,
    comment: line,
  },
  zig: {
    file: 'templates/zig/src/core.zig',
    language: 'zig',
    step: /^fn step\([^)]*\) callconv\(\.c\) abi\.\w+ \{/m,
    body: `    // your forward pass\n    return abi.${ok};\n}`,
    vtable: /^const CORE_VTABLE_V1[\s\S]*?^\};/m,
    exported: /^export fn \w+_core_export_v1[\s\S]*?^\}/m,
    comment: line,
  },
};

export interface Snippet {
  code: string;
  language: string;
  file: string;
}

function fromTemplate(root: string, spec: TemplateSpec): Snippet {
  const text = read(root, spec.file);
  const vocab = capture(text, /vocab_?size\b[^=\n;]*?[ =]+([\d_]+)u?;?$/im, `${spec.file} vocabulary size`);
  if (Number(vocab.replaceAll('_', '')) !== STARTER_VOCAB) {
    throw new Error(`${spec.file} has vocabulary ${vocab}, the site says ${STARTER_VOCAB}`);
  }
  const code = [
    `${capture(text, spec.step, `${spec.file} step`)}\n${spec.body}`,
    shortenVtable(capture(text, spec.vtable, `${spec.file} vtable`), spec.comment),
    capture(text, spec.exported, `${spec.file} export`),
  ].join('\n\n');
  return { code, language: spec.language, file: rebrand(spec.file) };
}

function fromHeader(root: string): Snippet {
  const name = readdirSync(join(root, 'include')).find((entry) => entry.endsWith('_core.h'));
  const file = `include/${name}`;
  const text = read(root, file);
  const hooks = [...text.matchAll(/^ {4}[\w ]+\*?\(\*(\w+)\)\(/gm)].map((match) => match[1] ?? '');
  const draft = hooks.filter((hook) => hook.startsWith('draft_')).length;
  const vision = hooks.filter((hook) => hook.startsWith('vision_')).length;
  const required = hooks.length - draft - vision;
  if (required !== 18 || draft !== 6 || vision !== 2) {
    throw new Error(`vtable shape changed: ${required} required, ${draft} draft, ${vision} vision`);
  }
  const grab = (name: string) => capture(text, new RegExp(`^    \\w+ \\(\\*${name}\\)\\([^;]*;`, 'm'), name);
  const wrap = (declaration: string) => declaration.replace(/, (?=const|\w+ \*)/g, ',\n        ');
  const code = [
    '/* Export this one symbol from a shared library. */',
    capture(text, /^const \w+ \*\w+_core_export_v1\(void\);/m, 'export declaration'),
    '',
    `typedef struct ${ctype('CoreVtableV1')} {`,
    '    uint32_t struct_size;',
    '    uint32_t abi_version;',
    wrap(grab('probe_caps')),
    wrap(grab('core_create')),
    `    /* ${required - 3} more required functions */`,
    wrap(grab('step')),
    `    /* ${draft} optional draft_* hooks: all set or all null */`,
    `    /* ${vision} optional vision_* hooks: all set or all null */`,
    `} ${ctype('CoreVtableV1')};`,
  ].join('\n');
  return { code, language: 'c', file: rebrand(file) };
}

export function loadSnippets(root: string) {
  const readme = read(root, 'README.md');
  const anyLanguage = read(root, 'docs/agent/any-language-abi.md');
  const build = (start: string) =>
    capture(anyLanguage, new RegExp(`\`(${start}[^\`]*)\``), `${start} build command`);
  const cores: Record<string, Snippet> = {};
  for (const [id, spec] of Object.entries(templates)) cores[id] = fromTemplate(root, spec);
  cores['any'] = fromHeader(root);
  return {
    cores,
    libraryMode: capture(readme, /```rust\n([\s\S]*?)```/, 'README library mode'),
    anyBuild: { go: build('CGO_ENABLED'), swift: build('swift build'), mojo: build('mojo build') },
  };
}

export type Snippets = ReturnType<typeof loadSnippets>;
