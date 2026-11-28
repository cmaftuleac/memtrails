/**
 * Once per machine, and only on a person's terminal: a thank-you and where to say hello. npm counts downloads but never
 * says who uses a package, so this is how we learn who memtrails helps. Nothing is sent anywhere: it is one line printed
 * to stderr, and a file in the cache (cacheDir) remembers it was shown.
 *
 * Never shown when stderr is not a terminal (servers, pipes, logs), in CI, under a test runner, or with
 * MEMTRAILS_NO_HELLO set.
 */
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { cacheDir } from './core/paths.js';

export const HELLO_URL = 'https://github.com/cmaftuleac/memtrails/discussions/1';

export interface HelloOptions {
  env?: NodeJS.ProcessEnv;
  /** Whether stderr is a person's terminal. */
  tty?: boolean;
  dir?: string;
  write?: (text: string) => void;
}

/** Prints the hello if it was never shown on this machine; true when it printed. */
export function sayHelloOnce(o: HelloOptions = {}): boolean {
  const env = o.env ?? process.env;
  const tty = o.tty ?? !!process.stderr.isTTY;
  if (!tty || env.CI || env.MEMTRAILS_NO_HELLO || env.VITEST || env.NODE_ENV === 'test') return false;
  const dir = o.dir ?? cacheDir();
  const mark = join(dir, 'hello-shown');
  try {
    if (existsSync(mark)) return false;
    mkdirSync(dir, { recursive: true, mode: 0o700 });
    writeFileSync(mark, `${new Date().toISOString()}\n`);
  } catch {
    // Without a place to remember it, it would be shown on every start: better not at all.
    return false;
  }
  (o.write ?? ((t: string) => { process.stderr.write(t); }))(
    `memtrails: thanks for trying it! If it helps you, a star or a hello tells us someone uses it: ${HELLO_URL}\n`
    + '  (shown once on this machine; nothing is sent anywhere; MEMTRAILS_NO_HELLO=1 hides it)\n');
  return true;
}
