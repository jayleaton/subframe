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
  const cross = (x: number, y: number) => `<path d="M${x - 12} ${y}h24M${x} ${y - 12}v24" stroke="${BLUE}" stroke-width="2"/>`;
  const layer = (y: number, color: string, text: string, name: string, detail: string, hatch: string) =>
    `<rect x="820" y="${y}" width="316" height="96" fill="${GROUND}" stroke="${color}" stroke-width="2"/><rect x="820" y="${y}" width="20" height="96" fill="url(#${hatch})" stroke="${color}" stroke-width="2"/><text x="860" y="${y + 43}" ${sans} font-weight="700" font-size="28" fill="${text}">${esc(name)}</text><text x="860" y="${y + 74}" ${mono} font-size="19" fill="#a9c0e2">${esc(detail)}</text>`;
  const cell = (x: number, label: string, value: string) =>
    `<path d="M${x} 540v58" stroke="${RULE}"/><text x="${x + 18}" y="562" ${mono} font-size="15" fill="#a9c0e2">${label}</text><text x="${x + 18}" y="586" ${mono} font-size="20" fill="#eaf2ff">${esc(value)}</text>`;
  const split = brand.headline.lastIndexOf(' ');
  const [first, second] = [brand.headline.slice(0, split), brand.headline.slice(split + 1)];
  return `<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
<defs>
<pattern id="minor" width="20" height="20" patternUnits="userSpaceOnUse"><path d="M20 0H0V20" fill="none" stroke="${BLUE}" stroke-opacity="0.035"/></pattern>
<pattern id="major" width="100" height="100" patternUnits="userSpaceOnUse"><path d="M100 0H0V100" fill="none" stroke="${BLUE}" stroke-opacity="0.08"/></pattern>
<pattern id="ours" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)"><path d="M0 0H8" stroke="${BLUE}" stroke-width="2"/></pattern>
<pattern id="yours" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d="M0 0H8" stroke="${ORANGE}" stroke-width="2"/></pattern>
</defs>
<rect width="1200" height="630" fill="${GROUND}"/>
<rect width="1200" height="630" fill="url(#minor)"/>
<rect width="1200" height="630" fill="url(#major)"/>
<rect x="32" y="32" width="1136" height="566" fill="none" stroke="${RULE}" stroke-width="1.5"/>
${cross(32, 32)}${cross(1168, 32)}${cross(32, 598)}${cross(1168, 598)}
${logoOnDark('x="64" y="56" width="52" height="52"')}
<text x="134" y="95" ${sans} font-weight="700" font-size="38" fill="#fff">${esc(brand.name)}</text>
${layer(62, BLUE, BLUE, `${brand.name} chassis`, 'Rust serving shell', 'ours')}
${layer(400, ORANGE, '#ff8052', 'Your model core', 'Kernels + weights', 'yours')}
<text ${sans} font-weight="800" font-size="78" letter-spacing="-2.5" fill="#eaf2ff"><tspan x="61" y="184">${esc(first)}</tspan><tspan x="61" y="258">${esc(second)}</tspan></text>
<text x="64" y="302" ${mono} font-size="22" fill="#a9c0e2">HTTP + SSE / batching / speculation / prefix cache</text>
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
