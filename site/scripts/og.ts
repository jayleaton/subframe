import { brand, ctype, exportSymbol, header, siteHost } from '../src/brand.ts';
import { esc } from '../src/html.ts';
import { logoOnDark } from '../src/logo.ts';

const BLUE = '#80b4ff';
const ORANGE = '#ff6028';
const GROUND = '#0b1c36';
const RULE = '#5b82b8';

/** The 1200x630 share card: one drawing sheet, cut by the same line as the product. */
export function ogSvg(): string {
  const sans = 'font-family="Archivo, Archivo Variable, sans-serif"';
  const mono = 'font-family="CommitMonoV143 ExtLt, Commit Mono, monospace"';
  const cross = (x: number, y: number) => `<path d="M${x - 12} ${y}h24M${x} ${y - 12}v24" stroke="#eaf2ff" stroke-width="2"/>`;
  const slot = (y: number, tokens: number) =>
    Array.from({ length: 9 }, (_, i) => {
      const color = i === tokens - 1 ? ORANGE : BLUE;
      return `<rect x="${857 + i * 30}" y="${y}" width="22" height="22" stroke="${i < tokens ? color : '#2c4a75'}" fill="${i < tokens ? color : 'none'}"/>`;
    }).join('');
  const cell = (x: number, label: string, value: string) =>
    `<path d="M${x} 540v58" stroke="${RULE}"/><text x="${x + 18}" y="562" ${mono} font-size="15" fill="#a9c0e2">${label}</text><text x="${x + 18}" y="586" ${mono} font-size="20" fill="#eaf2ff">${esc(value)}</text>`;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
<defs>
<pattern id="minor" width="20" height="20" patternUnits="userSpaceOnUse"><path d="M20 0H0V20" fill="none" stroke="${BLUE}" stroke-opacity="0.09"/></pattern>
<pattern id="major" width="100" height="100" patternUnits="userSpaceOnUse"><path d="M100 0H0V100" fill="none" stroke="${BLUE}" stroke-opacity="0.2"/></pattern>
</defs>
<rect width="1200" height="630" fill="${GROUND}"/>
<rect width="1200" height="630" fill="url(#minor)"/>
<rect width="1200" height="630" fill="url(#major)"/>
<rect x="32" y="32" width="1136" height="566" fill="none" stroke="${RULE}" stroke-width="1.5"/>
${cross(32, 32)}${cross(1168, 32)}${cross(32, 598)}${cross(1168, 598)}
${logoOnDark('x="64" y="56" width="52" height="52"')}
<text x="134" y="95" ${sans} font-weight="700" font-size="38" fill="#fff">${esc(brand.name)}</text>
<text x="64" y="148" ${mono} font-size="28" fill="${BLUE}">The ${esc(brand.kind)}</text>
<path d="M857 58v14M1119 58v14M857 65h84M1035 65h84" stroke="${RULE}" stroke-width="1.5"/>
<text x="988" y="70" ${mono} font-size="15" text-anchor="middle" fill="#a9c0e2">one batch</text>
${slot(86, 7)}${slot(116, 4)}${slot(146, 9)}
<text x="60" y="246" ${sans} font-weight="800" font-size="92" letter-spacing="-3" fill="#eaf2ff">We wrote the server.</text>
<text x="64" y="293" ${mono} font-size="22" fill="#a9c0e2">HTTP + SSE / batching / speculation / prefix cache</text>
<path d="M32 334H1168" stroke="${ORANGE}" stroke-width="3" stroke-dasharray="34 8 6 8"/>
<rect x="820" y="310" width="316" height="48" fill="${GROUND}" stroke="${ORANGE}" stroke-width="2"/>
<text x="978" y="342" ${mono} font-size="24" text-anchor="middle" fill="#ff8052">${esc(header)}</text>
<text x="60" y="448" ${sans} font-weight="800" font-size="92" letter-spacing="-1" fill="${GROUND}" stroke="${ORANGE}" stroke-width="5" paint-order="stroke">You write step().</text>
<text x="64" y="502" ${mono} font-size="22" fill="#a9c0e2">const ${esc(ctype('CoreVtableV1'))} *${esc(exportSymbol)}(void);</text>
<rect x="32" y="540" width="1136" height="58" fill="${GROUND}" stroke="${RULE}" stroke-width="1.5"/>
${cell(32, 'LANGUAGE', 'C / C++ / Rust / Zig / any C ABI')}${cell(520, 'ABI', `v${brand.abiVersion}`)}${cell(640, 'SCALE', '1:1')}
<path d="M860 540v58" stroke="${RULE}"/>
<text x="1144" y="580" ${sans} font-weight="700" font-size="32" text-anchor="end" fill="#fff">${esc(siteHost)}</text>
</svg>`;
}
