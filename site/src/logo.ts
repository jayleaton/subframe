/** The Nested SubFrame mark on a 16 x 16 grid: the frame is the server, the core is yours. */
const FRAME = 'M2 0H15A1 1 0 0 1 16 1V2A1 1 0 0 1 15 3H4A1 1 0 0 0 3 4V15A1 1 0 0 1 2 16H1A1 1 0 0 1 0 15V2A2 2 0 0 1 2 0Z';
const CORE =
  'M7 5H14A2 2 0 0 1 16 7V14A2 2 0 0 1 14 16H7A2 2 0 0 1 5 14V7A2 2 0 0 1 7 5Z M8 8.8V12.2A0.8 0.8 0 0 0 8.8 13H12.2A0.8 0.8 0 0 0 13 12.2V8.8A0.8 0.8 0 0 0 12.2 8H8.8A0.8 0.8 0 0 0 8 8.8Z';

const ON_LIGHT = { frame: '#174e99', core: '#e04409' };
const ON_DARK = { frame: '#80b4ff', core: '#ff6028' };
/** Follows the page theme; the two custom properties hold the same pairs. */
const THEMED = { frame: 'var(--logo-frame)', core: 'var(--logo-core)' };

export const favicon = `<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 16 16">
<title>SubFrame — Nested SubFrame</title>
<style>@media (prefers-color-scheme:dark){#frame{fill:${ON_DARK.frame}}#core{fill:${ON_DARK.core}}}</style>
<path id="frame" fill="${ON_LIGHT.frame}" d="${FRAME}"/>
<path id="core" fill="${ON_LIGHT.core}" d="${CORE}"/>
</svg>
`;

const draw = (attributes: string, colors: typeof THEMED) =>
  `<svg xmlns="http://www.w3.org/2000/svg" ${attributes} viewBox="0 0 16 16"><path style="fill:${colors.frame}" d="${FRAME}"/><path style="fill:${colors.core}" d="${CORE}"/></svg>`;

export const logo = (attributes: string) => draw(attributes, THEMED);
export const logoOnDark = (attributes: string) => draw(attributes, ON_DARK);

/** iOS rounds the corners itself and shows transparency as black, so this one has a ground. */
export const touchIcon = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 28 28"><rect width="28" height="28" fill="#091a32"/>${logoOnDark('x="6" y="6" width="16" height="16"')}</svg>`;
