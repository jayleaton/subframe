/**
 * Run the landing page's quickstart on fresh scaffolds and fail if any recorded output differs.
 * Needs the CLI (`cargo build --bin <cli>`) and the C, C++, Rust and Zig toolchains.
 */
import { spawn, spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync } from 'node:fs';
import { createServer } from 'node:net';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { brand, rebrand, sourceNames } from '../src/brand.ts';
import { languages, pluginManifest, quickstart } from '../src/data/languages.ts';
import type { Language } from '../src/data/languages.ts';

const root = join(import.meta.dirname, '../..');
const work = mkdtempSync(join(tmpdir(), 'scaffolds-'));
const bin = join(work, 'bin');
mkdirSync(bin);
symlinkSync(join(root, 'target/debug', sourceNames.cli), join(bin, brand.cli));
const env = { ...process.env, PATH: `${bin}:${process.env['PATH']}` };

function run(command: string, cwd: string): string {
  const { status, stdout, stderr } = spawnSync('bash', ['-ec', command], { cwd, env, encoding: 'utf8' });
  if (status !== 0) throw new Error(`exit ${status}: ${command}\n${stdout}${stderr}`);
  return rebrand(stdout + stderr);
}

function expectLine(output: string, line: string): void {
  if (!output.split('\n').includes(line)) throw new Error(`expected: ${line}\n  actual: ${output.trim()}`);
}

const freePort = () =>
  new Promise<number>((resolve) => {
    const probe = createServer().listen(0, '127.0.0.1', () => {
      const { port } = probe.address() as AddressInfo;
      probe.close(() => resolve(port));
    });
  });

/** Start the server on a free port, wait for its first line and one healthy response. */
async function serve(command: string, expected: string, cwd: string): Promise<void> {
  const port = String(await freePort());
  const server = spawn('bash', ['-c', `exec ${command.replace('8080', port)}`], { cwd, env });
  try {
    const line = await new Promise<string>((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`no output from: ${command}`)), 20_000);
      let output = '';
      const read = (chunk: Buffer) => {
        output += chunk;
        if (!output.includes('\n')) return;
        clearTimeout(timer);
        resolve(output.split('\n')[0] ?? '');
      };
      server.stdout.on('data', read);
      server.stderr.on('data', read);
    });
    expectLine(rebrand(line).replace(port, '8080'), expected);
    const health = await fetch(`http://127.0.0.1:${port}/health`);
    if (!health.ok) throw new Error(`/health answered ${health.status}`);
  } finally {
    server.kill();
  }
}

async function check(language: Language): Promise<void> {
  const parent = join(work, language.id);
  const cwd = join(parent, 'my-core');
  mkdirSync(parent);
  const [create, contract, bench, server] = quickstart(language, {});
  if (!create || !contract || !bench || !server) throw new Error('the quickstart no longer has four steps');
  expectLine(run(create.command, parent), create.output);
  expectLine(run(contract.command, cwd), contract.output);
  run(bench.command, cwd);
  await serve(server.command, server.output, cwd);
  if (language.id === 'zig') {
    const actual = rebrand(readFileSync(join(cwd, `${sourceNames.crate}.toml`), 'utf8')).trim();
    if (actual !== pluginManifest) throw new Error(`the scaffolded manifest differs:\n${actual}`);
  }
}

let failed = false;
try {
  for (const language of languages.filter(({ id }) => id !== 'any')) {
    try {
      await check(language);
      console.log(`ok   ${language.id}: scaffold, build, check-abi, bench-decode and serve match the site`);
    } catch (error) {
      failed = true;
      console.error(`FAIL ${language.id}: ${error instanceof Error ? error.message : error}`);
    }
  }
} finally {
  rmSync(work, { recursive: true, force: true });
}
process.exitCode = failed ? 1 : 0;
