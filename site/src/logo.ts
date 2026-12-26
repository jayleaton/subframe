/** The Nested SubFrame mark on a 16 x 16 grid: the frame is the server, the core is yours. */
const FRAME = 'M2 0H15A1 1 0 0 1 16 1V2A1 1 0 0 1 15 3H4A1 1 0 0 0 3 4V15A1 1 0 0 1 2 16H1A1 1 0 0 1 0 15V2A2 2 0 0 1 2 0Z';
const CORE =
  'M7 5H14A2 2 0 0 1 16 7V14A2 2 0 0 1 14 16H7A2 2 0 0 1 5 14V7A2 2 0 0 1 7 5Z M8 8.8V12.2A0.8 0.8 0 0 0 8.8 13H12.2A0.8 0.8 0 0 0 13 12.2V8.8A0.8 0.8 0 0 0 12.2 8H8.8A0.8 0.8 0 0 0 8 8.8Z';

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
