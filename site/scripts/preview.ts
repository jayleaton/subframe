import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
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
  '.woff2': 'font/woff2',
  '.xml': 'application/xml',
};

createServer(async (request, response) => {
  const path = decodeURIComponent(new URL(request.url ?? '/', 'http://localhost').pathname);
  const file = normalize(path.slice(basePath.length)).replace(/\/$/, '/index.html');
  try {
    const body = await readFile(join(dist, file));
    response.writeHead(200, { 'content-type': types[extname(file)] ?? 'text/plain; charset=utf-8' }).end(body);
  } catch {
    response.writeHead(404, { 'content-type': 'text/html; charset=utf-8' }).end(await readFile(join(dist, '404.html')));
  }
}).listen(port, '127.0.0.1', () => console.log(`http://127.0.0.1:${port}${basePath}/`));
