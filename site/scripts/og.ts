import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { initWasm, Resvg } from '@resvg/resvg-wasm';
import { brand, ctype, exportSymbol, siteHost } from '../src/brand.ts';
import { esc } from '../src/html.ts';
import { logo } from '../src/logo.ts';

const require = createRequire(import.meta.url);

/** The 1200x630 share card. The card is split by the same line as the product. */
export function ogSvg(): string {
  const sans = 'font-family="Archivo, Archivo Variable, sans-serif"';
  const mono = 'font-family="CommitMonoV143 ExtLt, Commit Mono, monospace"';
  const request = (y: number, tokens: number, x: number) =>
    Array.from(
      { length: 9 },
      (_, i) =>
        `<rect x="${x + i * 30}" y="${y}" width="24" height="24" fill="#7db1ff" fill-opacity="${i < tokens ? 1 : 0.16}"/>`,
    ).join('');
  return `<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
<rect width="1200" height="630" fill="#0b1524"/>
<rect y="352" width="1200" height="278" fill="#ff5a26"/>
${logo('x="64" y="54" width="48" height="48"')}
<text x="130" y="91" ${sans} font-weight="700" font-size="36" fill="#fff">${esc(brand.name)}</text>
<text x="60" y="222" ${sans} font-weight="800" font-size="92" letter-spacing="-3" fill="#fff">We wrote the server.</text>
<text x="64" y="296" ${mono} font-size="23" fill="#a9c4e8">HTTP + SSE / batching / speculation / prefix cache</text>
${request(48, 7, 866)}${request(80, 4, 866)}${request(112, 9, 866)}
<rect y="348" width="1200" height="8" fill="#fff"/>
<rect x="832" y="322" width="304" height="60" fill="#fff"/>
<text x="984" y="361" ${mono} font-size="24" text-anchor="middle" fill="#0b1524">one C11 header</text>
<text x="60" y="484" ${sans} font-weight="800" font-size="92" letter-spacing="-3" fill="#0b1524">You write step().</text>
<text x="64" y="548" ${mono} font-size="23" fill="#0b1524">const ${esc(ctype('CoreVtableV1'))} *${esc(exportSymbol)}(void);</text>
<text x="64" y="586" ${mono} font-size="23" fill="#0b1524">C / C++ / Rust / Zig / anything with a C ABI</text>
<text x="1136" y="586" ${sans} font-weight="700" font-size="32" text-anchor="end" fill="#0b1524">${esc(siteHost)}</text>
</svg>`;
}

export async function renderPng(svg: string): Promise<Uint8Array> {
  await initWasm(readFileSync(require.resolve('@resvg/resvg-wasm/index_bg.wasm')));
  const font = (path: string) => readFileSync(require.resolve(path));
  const fontBuffers = [
    font('@fontsource-variable/archivo/files/archivo-latin-standard-normal.woff2'),
    font('@fontsource/commit-mono/files/commit-mono-latin-400-normal.woff2'),
  ];
  return new Resvg(svg, { font: { fontBuffers, defaultFontFamily: 'Archivo' } }).render().asPng();
}
