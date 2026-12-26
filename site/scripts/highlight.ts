import hljs from 'highlight.js/lib/core';
import type { LanguageFn } from 'highlight.js';
import bash from 'highlight.js/lib/languages/bash';
import c from 'highlight.js/lib/languages/c';
import cpp from 'highlight.js/lib/languages/cpp';
import ini from 'highlight.js/lib/languages/ini';
import json from 'highlight.js/lib/languages/json';
import rust from 'highlight.js/lib/languages/rust';
import { esc } from '../src/html.ts';

const zig: LanguageFn = (api) => ({
  name: 'Zig',
  keywords: {
    keyword:
      'const var fn pub export extern return if else while for switch orelse catch try defer errdefer struct enum union comptime inline callconv',
    type: 'void bool u8 u16 u32 u64 usize i32 i64 f32 f64 anyopaque',
    literal: 'null true false undefined',
  },
  contains: [
    api.COMMENT('//', '$'),
    api.QUOTE_STRING_MODE,
    api.C_NUMBER_MODE,
    { scope: 'built_in', begin: /@\w+/ },
    { begin: [/fn/, /\s+/, /\w+/], beginScope: { 1: 'keyword', 3: 'title.function' } },
  ],
});

for (const [name, language] of Object.entries({ bash, c, cpp, ini, json, rust, zig })) {
  hljs.registerLanguage(name, language);
}

const aliases: Record<string, string> = { sh: 'bash', toml: 'ini' };

export function highlight(code: string, language: string): string {
  const name = aliases[language] ?? language;
  return hljs.getLanguage(name) ? hljs.highlight(code, { language: name }).value : esc(code);
}

const languageNames: Record<string, string> = {
  bash: 'Shell',
  c: 'C',
  cpp: 'C++',
  ini: 'TOML',
  json: 'JSON',
  rust: 'Rust',
  zig: 'Zig',
};

const WRAPPED_LINES = 2;

/**
 * A highlighted, copyable code block. One or two lines wrap beside the copy button; anything
 * longer scrolls at full width under a title bar that holds the button.
 */
export function codeBlock(code: string, language: string, label = ''): string {
  const text = code.replace(/\n$/, '');
  const wrapped = !label && text.split('\n').length <= WRAPPED_LINES;
  const title = label || (languageNames[aliases[language] ?? language] ?? 'Text');
  return `<div class="code${wrapped ? ' wrapped' : ''}">${wrapped ? '' : `<div class="code-label">${esc(title)}</div>`}<button class="code-copy" type="button" data-copy aria-label="Copy code">Copy</button><pre tabindex="0"><code>${highlight(text, language)}</code></pre></div>`;
}
