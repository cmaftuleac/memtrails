import { existsSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { HELLO_URL, sayHelloOnce } from './hello.js';

const fresh = (): string => mkdtempSync(join(tmpdir(), 'memtrails-hello-'));

describe('the first-run hello', () => {
  it('is shown once on a terminal, then remembered', () => {
    const dir = fresh();
    const out: string[] = [];
    const write = (t: string): void => { out.push(t); };
    expect(sayHelloOnce({ env: {}, tty: true, dir, write })).toBe(true);
    expect(out.join('')).toContain(HELLO_URL);
    expect(out.join('')).toContain('nothing is sent anywhere');
    expect(existsSync(join(dir, 'hello-shown'))).toBe(true);
    expect(sayHelloOnce({ env: {}, tty: true, dir, write })).toBe(false);
    expect(out).toHaveLength(1);
  });

  it('is never shown off a terminal, in CI, under a test runner or when switched off', () => {
    const write = (): void => { throw new Error('printed'); };
    expect(sayHelloOnce({ env: {}, tty: false, dir: fresh(), write })).toBe(false);
    expect(sayHelloOnce({ env: { CI: 'true' }, tty: true, dir: fresh(), write })).toBe(false);
    expect(sayHelloOnce({ env: { VITEST: 'true' }, tty: true, dir: fresh(), write })).toBe(false);
    expect(sayHelloOnce({ env: { NODE_ENV: 'test' }, tty: true, dir: fresh(), write })).toBe(false);
    expect(sayHelloOnce({ env: { MEMTRAILS_NO_HELLO: '1' }, tty: true, dir: fresh(), write })).toBe(false);
  });

  it('stays quiet when it has nowhere to remember it was shown', () => {
    const write = (): void => { throw new Error('printed'); };
    expect(sayHelloOnce({ env: {}, tty: true, dir: '/dev/null/memtrails', write })).toBe(false);
  });
});
