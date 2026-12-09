// Builds tests/fixtures/exports_0.6.0.json from the published browser-gnn 0.6.0 tarball.
// Usage: node mkfixture.mjs <path to package/dist/index.js> > exports_0.6.0.json
import { pathToFileURL } from 'node:url';
const mod = await import(pathToFileURL(process.argv[2]).href);
const skip = new Set(['length', 'name', 'prototype']);
const out = {};
for (const name of Object.keys(mod).sort()) {
  const v = mod[name];
  if (typeof v === 'function') {
    const isClass = /^class\s/.test(Function.prototype.toString.call(v));
    out[name] = {
      kind: isClass ? 'class' : 'function',
      arity: v.length,
      statics: Object.getOwnPropertyNames(v).filter(n => !skip.has(n)).sort(),
      methods: v.prototype ? Object.getOwnPropertyNames(v.prototype).filter(n => n !== 'constructor').sort() : [],
    };
  } else if (v && typeof v === 'object') {
    out[name] = { kind: 'object', keys: Object.keys(v).sort() };
  } else {
    out[name] = { kind: typeof v };
  }
}
console.log(JSON.stringify({
  package: 'browser-gnn', version: '0.6.0',
  source: 'runtime exports of dist/index.js in the published npm tarball',
  exports: out,
}, null, 1));
