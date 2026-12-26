import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, resolve, sep } from 'node:path';
import { basePath } from '../src/brand.ts';

const dist = join(import.meta.dirname, '../dist');
const port = Number(process.argv[2] ?? 4173);
const types: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
  '.woff2': 'font/woff2',
  '.xml': 'application/xml',
};

/** Map a request to a file inside dist, or undefined when it is malformed or points elsewhere. */
function resolveRequest(requestUrl: string): string | undefined {
  let path: string;
  try {
    path = decodeURIComponent(new URL(requestUrl, 'http://localhost').pathname);
  } catch {
    return undefined;
  }
  if (path !== basePath && !path.startsWith(`${basePath}/`)) return undefined;
  const relative = path.slice(basePath.length) || '/';
  const file = resolve(dist, `.${relative.endsWith('/') ? `${relative}index.html` : relative}`);
  return file.startsWith(dist + sep) ? file : undefined;
}

createServer(async (request, response) => {
  const file = resolveRequest(request.url ?? '/');
  try {
    if (!file) throw new Error('not found');
    const body = await readFile(file);
    response.writeHead(200, { 'content-type': types[extname(file)] ?? 'text/plain; charset=utf-8' }).end(body);
  } catch {
    response.writeHead(404, { 'content-type': 'text/html; charset=utf-8' }).end(await readFile(join(dist, '404.html')));
  }
}).listen(port, '127.0.0.1', () => console.log(`http://127.0.0.1:${port}${basePath}/`));
