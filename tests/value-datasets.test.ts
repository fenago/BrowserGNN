/**
 * Value tests for the dataset loaders that arrived with the 0.6.0 work.
 *
 *  - KarateClub is the real Zachary network: its edges and labels are compared with
 *    the published data (the 78 friendships, and the club each member joined after the
 *    split as recorded in NetworkX's `karate_club_graph`).
 *  - CoraDataset, CiteseerDataset and PubMedDataset do NOT contain the real citation
 *    networks. load() generates a random graph with a similar shape. The tests check
 *    that this is stated in the result, that it needs no network, and that the
 *    generator does what it documents.
 *
 * Every test runs with `fetch` replaced by a function that throws, so a loader that
 * tried to reach the network would fail here.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { KarateClub, CoraDataset, CiteseerDataset, PubMedDataset, Planetoid } from '../src';
import { KARATE_EDGES } from './fixtures/karate';

let fetchCalls = 0;
beforeEach(() => {
  fetchCalls = 0;
  vi.stubGlobal('fetch', () => {
    fetchCalls++;
    throw new Error('network access attempted in a dataset test');
  });
});
afterEach(() => {
  expect(fetchCalls, 'dataset loaders must not use the network').toBe(0);
  vi.unstubAllGlobals();
});

/** Members of Mr. Hi's club after the split (NetworkX karate_club_graph, attribute "club"). */
const MR_HI = new Set([0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 16, 17, 19, 21]);

describe('KarateClub: the real network, bundled', () => {
  it('has the 78 published friendships, each in both directions, and nothing else', () => {
    const { graph } = KarateClub.load();
    expect(graph.numNodes).toBe(34);
    expect(graph.numEdges).toBe(156);
    const got = new Set<string>();
    for (let e = 0; e < graph.numEdges; e++) {
      got.add(`${graph.edgeIndex[e]}-${graph.edgeIndex[graph.numEdges + e]}`);
    }
    expect(got.size).toBe(156);
    for (const [a, b] of KARATE_EDGES) {
      expect(got.has(`${a}-${b}`), `${a}-${b}`).toBe(true);
      expect(got.has(`${b}-${a}`), `${b}-${a}`).toBe(true);
    }
    expect(KarateClub.info()).toMatchObject({ numNodes: 34, numEdges: 78, numClasses: 2 });
  });

  it('labels every member with the club they joined: 17 and 17, member 8 with Mr. Hi', () => {
    const { labels, numClasses, nodeNames } = KarateClub.load();
    expect(numClasses).toBe(2);
    expect(Array.from(labels)).toEqual(Array.from({ length: 34 }, (_, i) => (MR_HI.has(i) ? 0 : 1)));
    expect(labels[8]).toBe(0);
    expect(nodeNames[0]).toBe('Mr. Hi');
    expect(nodeNames[33]).toBe('John A.');
  });

  it('default features are one-hot (the identity matrix), which carry no label information', () => {
    const { graph } = KarateClub.load();
    expect(graph.numFeatures).toBe(34);
    for (let i = 0; i < 34; i++) {
      for (let f = 0; f < 34; f++) {
        expect(graph.x.data[i * 34 + f]).toBe(i === f ? 1 : 0);
      }
    }
  });

  it('with another feature count the features are built from the labels (documented: not for evaluation)', () => {
    // Documented behaviour: the first half of the features is in [0.5, 1) for club 0 and
    // [0, 0.5) for club 1, the second half the other way round. The label can be read
    // straight from one feature, so accuracy with these features means nothing.
    const { graph, labels } = KarateClub.load(4);
    for (let i = 0; i < 34; i++) {
      expect(graph.x.data[i * 4]! >= 0.5).toBe(labels[i] === 0);
      expect(graph.x.data[i * 4 + 3]! >= 0.5).toBe(labels[i] === 1);
    }
  });
});

const SYNTHETIC: Array<[string, typeof CoraDataset, { numNodes: number; numEdges: number; numFeatures: number; numClasses: number }, number, number]> = [
  // name, loader, published statistics of the real dataset (Yang et al. 2016), train ratio, val ratio
  ['cora', CoraDataset, { numNodes: 2708, numEdges: 5429, numFeatures: 1433, numClasses: 7 }, 0.052, 0.185],
  ['citeseer', CiteseerDataset as never, { numNodes: 3327, numEdges: 4732, numFeatures: 3703, numClasses: 6 }, 0.036, 0.15],
  ['pubmed', PubMedDataset as never, { numNodes: 19717, numEdges: 44338, numFeatures: 500, numClasses: 3 }, 0.003, 0.025],
];

describe('Cora, Citeseer, PubMed: synthetic stand-ins, generated offline', () => {
  for (const [name, Loader, real, trainRatio, valRatio] of SYNTHETIC) {
    it(`${name}: info() reports the real dataset's published statistics`, () => {
      expect(Loader.info()).toEqual(real);
    });

    it(`${name}: load() says it is synthetic and builds the documented graph`, () => {
      const scale = 0.1;
      const { graph, labels, info } = Loader.load(scale, 42);
      const n = Math.max(100, Math.floor(real.numNodes * scale));
      const undirected = Math.max(200, Math.floor(real.numEdges * scale));

      expect(info.synthetic).toBe(true);
      expect(info.name).toBe(`${name}_synthetic`);
      expect(graph.numNodes).toBe(n);
      expect(info.numNodes).toBe(n);
      expect(graph.numFeatures).toBe(Math.min(real.numFeatures, Math.floor(128 * scale) + 32));
      expect(info.numClasses).toBe(real.numClasses);

      // edges: the requested number, both directions, no self-loops, no duplicates
      expect(graph.numEdges).toBe(2 * undirected);
      expect(info.numEdges).toBe(2 * undirected);
      const seen = new Set<string>();
      let sameLabel = 0;
      for (let e = 0; e < graph.numEdges; e++) {
        const a = graph.edgeIndex[e]!;
        const b = graph.edgeIndex[graph.numEdges + e]!;
        expect(a).not.toBe(b);
        expect(a).toBeLessThan(n);
        expect(b).toBeLessThan(n);
        seen.add(`${a}-${b}`);
        if (labels[a] === labels[b]) sameLabel++;
      }
      expect(seen.size).toBe(graph.numEdges);
      for (const key of seen) {
        const [a, b] = key.split('-');
        expect(seen.has(`${b}-${a}`)).toBe(true);
      }
      // 70% of edges are drawn within a class and 30% at random, so the expected share of
      // same-class edges is 0.7 + 0.3 / numClasses (0.74 to 0.80); chance alone is 1 / numClasses
      const expectedShare = 0.7 + 0.3 / real.numClasses;
      expect(Math.abs(sameLabel / graph.numEdges - expectedShare)).toBeLessThan(0.06);

      // labels and features
      for (let i = 0; i < n; i++) expect(labels[i]).toBeLessThan(real.numClasses);
      for (let i = 0; i < n; i++) {
        let nonZero = 0;
        for (let f = 0; f < graph.numFeatures; f++) {
          const v = graph.x.data[i * graph.numFeatures + f]!;
          expect(v === 0 || v === 1).toBe(true);
          nonZero += v;
        }
        expect(nonZero).toBeGreaterThanOrEqual(1);
        expect(nonZero).toBeLessThanOrEqual(24);
      }

      // the three masks split the nodes exactly
      const count = (m: boolean[]) => m.filter(Boolean).length;
      const train = Math.floor(n * trainRatio);
      const val = Math.floor(n * valRatio);
      expect(count(info.trainMask)).toBe(train);
      expect(count(info.valMask)).toBe(val);
      expect(count(info.testMask)).toBe(n - train - val);
      for (let i = 0; i < n; i++) {
        expect(Number(info.trainMask[i]) + Number(info.valMask[i]) + Number(info.testMask[i])).toBe(1);
      }
    });

    it(`${name}: the same seed gives the same graph, another seed a different one`, () => {
      const a = Loader.load(0.05, 7);
      const b = Loader.load(0.05, 7);
      const c = Loader.load(0.05, 8);
      expect(Array.from(a.graph.edgeIndex)).toEqual(Array.from(b.graph.edgeIndex));
      expect(Array.from(a.labels)).toEqual(Array.from(b.labels));
      expect(Array.from(a.graph.x.data)).toEqual(Array.from(b.graph.x.data));
      expect(Array.from(a.labels)).not.toEqual(Array.from(c.labels));
    });
  }

  it('Planetoid.getInfo() reports the real statistics for the name it was given', () => {
    expect(new Planetoid('cora').getInfo()).toMatchObject({ name: 'cora', numNodes: 2708, numEdges: 5429, numFeatures: 1433, numClasses: 7 });
    expect(new Planetoid('pubmed').generateSynthetic(0.01, 1).info.synthetic).toBe(true);
  });
});
