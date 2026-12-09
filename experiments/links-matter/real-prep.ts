/**
 * Reads the Junyi problem log from standard input (CSV with a header row) and writes a
 * compact file of per-learner answer sequences for the 200 most-used exercises. The data
 * and this output stay outside the repository (see REAL_DATA_PLAN.md).
 *
 *   bsdtar -xOf junyi.rar '*junyi_ProblemLog_original.csv' | npx vite-node experiments/links-matter/real-prep.ts -- <exercise_table.csv> <out.json>
 */
import { createInterface } from 'node:readline';
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

const [tableFile, outFile] = process.argv.slice(2).filter(a => a !== '--');
if (!tableFile || !outFile) throw new Error('usage: real-prep.ts <exercise_table.csv> <out.json>');

export const SKILLS = 200, MIN_ANSWERS = 100, MAX_ANSWERS = 400, FOLDS = 30, PER_FOLD = 230;

const table = readFileSync(tableFile, 'utf8').replace(/^﻿/, '').split(/\r?\n/).filter(Boolean);
const head = table[0]!.split(',');
const nameIx = head.indexOf('name'), preIx = head.indexOf('prerequisites');
const prereq = new Map<string, string[]>();
for (const line of table.slice(1)) {
  // name and prerequisites are the first and third fields and contain no quoted commas; a multi-parent list is quoted
  const m = /^([^,]*),([^,]*),("([^"]*)"|[^,]*),/.exec(line);
  if (!m) throw new Error(`cannot parse exercise row: ${line.slice(0, 80)}`);
  prereq.set(m[1]!, (m[4] ?? m[3]!).split(',').map(s => s.trim()).filter(Boolean));
}
if (nameIx !== 0 || preIx !== 2) throw new Error('unexpected exercise table columns');

// per learner: a flat list [time, exerciseId * 2 + correct, time, ...] to keep 25 million rows in memory
const byUser = new Map<string, number[]>();
const exId = new Map<string, number>(), exName: string[] = [];
const usersPerExercise = new Map<string, Set<string>>();
let header: string[] | null = null, rows = 0, skipped = 0;
let ui = -1, ei = -1, ti = -1, ci = -1;
const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of rl) {
  if (!header) {
    header = line.replace(/^﻿/, '').split(',');
    ui = header.indexOf('user_id'); ei = header.indexOf('exercise'); ti = header.indexOf('time_done'); ci = header.indexOf('correct');
    if (ui < 0 || ei < 0 || ti < 0 || ci < 0) throw new Error(`unexpected log header: ${line.slice(0, 300)}`);
    continue;
  }
  const f = line.split(',');
  const ex = f[ei]!, user = f[ui]!, c = f[ci]!.toLowerCase();
  if (!prereq.has(ex) || (c !== 'true' && c !== 'false')) { skipped++; continue; }
  rows++;
  let list = byUser.get(user);
  if (!list) byUser.set(user, (list = []));
  let id = exId.get(ex);
  if (id === undefined) { id = exName.length; exId.set(ex, id); exName.push(ex); }
  list.push(Number(f[ti]), id * 2 + (c === 'true' ? 1 : 0));
  let set = usersPerExercise.get(ex);
  if (!set) usersPerExercise.set(ex, (set = new Set()));
  set.add(user);
}

const top = [...usersPerExercise.entries()].sort((a, b) => b[1].size - a[1].size || a[0].localeCompare(b[0])).slice(0, SKILLS).map(e => e[0]);
// index skills so that a prerequisite comes before its dependents where possible (order of first appearance in a depth-first walk)
const inTop = new Set(top);
const order: string[] = [], seen = new Set<string>();
const visit = (ex: string, stack: Set<string>) => {
  if (seen.has(ex) || stack.has(ex)) return;
  stack.add(ex);
  for (const p of prereq.get(ex) ?? []) if (inTop.has(p)) visit(p, stack);
  stack.delete(ex); seen.add(ex); order.push(ex);
};
for (const ex of [...top].sort()) visit(ex, new Set());
const index = new Map(order.map((ex, i) => [ex, i]));
const pairs: [number, number][] = [];
for (const ex of order) for (const p of prereq.get(ex) ?? []) if (inTop.has(p) && index.get(p)! !== index.get(ex)!) pairs.push([index.get(p)!, index.get(ex)!]);

const eligible: { key: string; answers: [number, number][] }[] = [];
for (const [user, list] of byUser) {
  const mine: [number, number, number][] = [];
  for (let i = 0; i < list.length; i += 2) {
    const k = index.get(exName[list[i + 1]! >> 1]!);
    if (k !== undefined) mine.push([list[i]!, k, list[i + 1]! & 1]);
  }
  if (mine.length < MIN_ANSWERS) continue;
  mine.sort((a, b) => a[0] - b[0]);
  eligible.push({ key: createHash('sha256').update(`links-matter:${user}`).digest('hex'), answers: mine.slice(0, MAX_ANSWERS).map(r => [r[1], r[2]]) });
}
eligible.sort((a, b) => a.key.localeCompare(b.key));
const used = eligible.slice(0, FOLDS * PER_FOLD);
if (used.length < FOLDS * PER_FOLD) throw new Error(`only ${used.length} eligible learners, need ${FOLDS * PER_FOLD}`);
writeFileSync(outFile, JSON.stringify({
  source: 'Junyi Academy Math Practicing Log (EDM 2015); non-commercial use only; evaluation only; do not commit',
  skills: order, pairs,
  stats: { logRows: rows, skippedRows: skipped, learnersInLog: byUser.size, eligibleLearners: eligible.length, usedLearners: used.length, links: pairs.length },
  learners: used.map(u => u.answers),
}));
console.log(JSON.stringify({ rows, skipped, learners: byUser.size, eligible: eligible.length, used: used.length, skills: order.length, links: pairs.length }));
