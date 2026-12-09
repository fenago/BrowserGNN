/**
 * Compatibility with the published browser-gnn 0.6.0.
 *
 * tests/fixtures/exports_0.6.0.json was taken from the 0.6.0 npm tarball by
 * tests/fixtures/make_exports_fixture.mjs: every name the package exported at run
 * time, what kind of thing it was, and for classes and functions their public
 * members and number of required arguments.
 *
 * Every one of those must still be there, so code written against 0.6.0 keeps working:
 *  - the name is exported and is the same kind of thing
 *  - a class still has every static and instance method it had
 *  - a function or constructor does not require more arguments than it did
 *  - an exported object still has every key it had
 */
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import * as lib from '../src';

interface Entry {
  kind: 'class' | 'function' | 'object' | 'string' | 'number' | 'boolean';
  arity?: number; statics?: string[]; methods?: string[]; keys?: string[];
}
const fixture = JSON.parse(
  readFileSync(fileURLToPath(new URL('./fixtures/exports_0.6.0.json', import.meta.url)), 'utf8')
) as { version: string; exports: Record<string, Entry> };

const current = lib as unknown as Record<string, unknown>;
const names = Object.keys(fixture.exports);

function kindOf(v: unknown): string {
  if (typeof v === 'function') return /^class\s/.test(Function.prototype.toString.call(v)) ? 'class' : 'function';
  return v !== null && typeof v === 'object' ? 'object' : typeof v;
}

describe('every export of browser-gnn 0.6.0 is still exported', () => {
  it('the fixture is the 0.6.0 list: 88 names, including the ones main had lost', () => {
    expect(fixture.version).toBe('0.6.0');
    expect(names.length).toBe(88);
    for (const n of ['ChebConv', 'EdgeConv', 'GlobalPool', 'TopKPool', 'CoraDataset', 'CiteseerDataset',
      'PubMedDataset', 'Planetoid', 'KarateClub']) {
      expect(names).toContain(n);
    }
  });

  it('no name is missing', () => {
    expect(names.filter(n => !(n in current))).toEqual([]);
  });

  for (const name of names) {
    const old = fixture.exports[name]!;
    it(`${name} (${old.kind})`, () => {
      const now = current[name];
      expect(kindOf(now)).toBe(old.kind);
      if (old.kind === 'class' || old.kind === 'function') {
        const fn = now as { length: number; prototype?: object } & Record<string, unknown>;
        expect(fn.length, 'required arguments').toBeLessThanOrEqual(old.arity!);
        const statics = Object.getOwnPropertyNames(fn);
        expect(old.statics!.filter(s => !statics.includes(s)), 'missing static members').toEqual([]);
        if (old.methods!.length > 0) {
          // methods may have moved to a base class, so look along the prototype chain
          // names starting with '_' are private in the TypeScript source and not part of the
          // API (0.6.0's Trainer had _copyGradients, the placeholder that never trained)
          const missing = old.methods!.filter(m => !m.startsWith('_') && !(m in (fn.prototype as object)));
          expect(missing, 'missing instance members').toEqual([]);
        }
      } else if (old.kind === 'object') {
        const keys = Object.keys(now as object);
        expect(old.keys!.filter(k => !keys.includes(k)), 'missing keys').toEqual([]);
      }
    });
  }

  it('VERSION is the package version', () => {
    const pkg = JSON.parse(readFileSync(fileURLToPath(new URL('../package.json', import.meta.url)), 'utf8')) as { version: string };
    expect(current.VERSION).toBe(pkg.version);
  });
});
