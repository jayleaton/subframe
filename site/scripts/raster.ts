import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { initWasm, Resvg } from '@resvg/resvg-wasm';

const require = createRequire(import.meta.url);
const load = (path: string) => readFileSync(require.resolve(path));

await initWasm(load('@resvg/resvg-wasm/index_bg.wasm'));
const fontBuffers = [
  load('@fontsource/space-grotesk/files/space-grotesk-latin-700-normal.woff2'),
  load('@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-500-normal.woff2'),
];

export const renderPng = (svg: string, width: number): Uint8Array =>
  new Resvg(svg, { fitTo: { mode: 'width', value: width }, font: { fontBuffers, defaultFontFamily: 'Space Grotesk' } })
    .render()
    .asPng();

/** Wrap one square PNG in an ICO container: a 6-byte header, a 16-byte directory entry, then the image. */
export function ico(png: Uint8Array, size: number): Uint8Array {
  const head = Buffer.alloc(22);
  head.writeUInt16LE(1, 2);
  head.writeUInt16LE(1, 4);
  head.writeUInt8(size, 6);
  head.writeUInt8(size, 7);
  head.writeUInt16LE(1, 10);
  head.writeUInt16LE(32, 12);
  head.writeUInt32LE(png.length, 14);
  head.writeUInt32LE(head.length, 18);
  return Buffer.concat([head, png]);
}
