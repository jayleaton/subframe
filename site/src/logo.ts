/** The Nested SubFrame mark on a 16 x 16 grid: the frame is the server, the core is yours. */
const FRAME = 'M0 0H16V3H3V16H0Z';
const CORE = 'M5 5H16V16H5Z M8 8V13H13V8Z';

/** Logo colors for dark surfaces. */
const ON_DARK = { frame: '#80b4ff', core: '#ff6028' };

export const favicon = `<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 16 16">
<title>SubFrame — Nested SubFrame</title>
<style>@media (prefers-color-scheme:dark){#frame{fill:${ON_DARK.frame}}#core{fill:${ON_DARK.core}}}</style>
<path id="frame" fill="#174e99" d="${FRAME}"/>
<path id="core" fill="#e04409" d="${CORE}"/>
</svg>
`;

/** The mark for the header, footer and share card, which are dark in both themes. */
export const logo = (attributes: string) =>
  `<svg ${attributes} viewBox="0 0 16 16"><path fill="${ON_DARK.frame}" d="${FRAME}"/><path fill="${ON_DARK.core}" d="${CORE}"/></svg>`;
