export const esc = (text: string) =>
  text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

export const each = <T>(items: readonly T[], render: (item: T, index: number) => string) =>
  items.map(render).join('');
