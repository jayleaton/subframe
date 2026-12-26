import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { brand, siteHost } from '../src/brand.ts';
import { languages, scaffoldCommand } from '../src/data/languages.ts';
import { esc } from '../src/html.ts';
import { logoOnDark } from '../src/logo.ts';

const PANEL = '#091a32';
const INK = '#eef5ff';
const SERVER = '#87baff';
const YOURS = '#ff703b';
const SOFT = '#b2c7e2';
const RULE = '#355476';

const sans = 'font-family="Space Grotesk"';
const mono = 'font-family="IBM Plex Mono Medium"';

/** The hero drawing as one still frame. The renderer has no custom properties, so the dark palette is written in. */
function assembly(place: string): string {
  const colors: Record<string, string> = { b: SERVER, o: YOURS, i: INK, p: PANEL };
  return readFileSync(join(import.meta.dirname, '../src/assets/subframe-hero-explainer.svg'), 'utf8')
    .replace(/<style>[\s\S]*?<\/style>/, `<style>.sf-guide,.sf-flash{opacity:0}.sf-demo text{font-family:"Space Grotesk";font-weight:700;font-size:20px;text-anchor:middle;fill:${INK}}</style>`)
    .replace(/var\(--sf-(\w)\)/g, (_, name) => colors[name] ?? '')
    .replace('<svg ', `<svg ${place} color="${SERVER}" `);
}

/** The 1200x630 share card: the hero of the landing page. */
export function ogSvg(): string {
  const [language] = languages;
  const lines = brand.headline
    .map((text, index) => `<tspan x="54" y="${262 + index * 91}">${esc(text)}</tspan>`)
    .join('');
  return `<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
<defs>
<pattern id="grid" x="640" y="78" width="27" height="27" patternUnits="userSpaceOnUse"><path d="M27 0H0V27" fill="none" stroke="${SERVER}" stroke-opacity="0.13"/></pattern>
<pattern id="stripe" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(30)"><path d="M2 0V8" stroke="${YOURS}" stroke-width="4"/></pattern>
</defs>
<rect width="1200" height="630" fill="${PANEL}"/>
<rect x="640" y="78" width="513" height="405" fill="url(#grid)"/>
<circle cx="896" cy="280" r="182" fill="none" stroke="${RULE}" stroke-width="1.5" stroke-dasharray="5 5"/>
${assembly('x="640" y="78" width="513" height="403"')}
${logoOnDark('x="60" y="52" width="42" height="42"')}
<text x="116" y="86" ${sans} font-weight="700" font-size="36" letter-spacing="-1.8" fill="${INK}">${esc(brand.name)}</text>
<rect x="60" y="142" width="52" height="15" fill="url(#stripe)"/>
<text x="128" y="156" ${mono} font-weight="500" font-size="17" letter-spacing="1.8" fill="${SERVER}">RUST SERVING SHELL / C11 ABI</text>
<text ${sans} font-weight="700" font-size="98" letter-spacing="-7" fill="${INK}">${lines}</text>
<rect x="518" y="431" width="13" height="13" fill="${YOURS}"/>
<path d="M60 522H1140" stroke="${SERVER}" stroke-width="1.5"/>
<text x="60" y="572" ${mono} font-weight="500" font-size="22" fill="${SOFT}"><tspan fill="${SERVER}">$</tspan> ${esc(language ? scaffoldCommand(language) : '')}</text>
<text x="1140" y="573" ${sans} font-weight="700" font-size="30" letter-spacing="-1" text-anchor="end" fill="${INK}">${esc(siteHost)}</text>
</svg>`;
}
