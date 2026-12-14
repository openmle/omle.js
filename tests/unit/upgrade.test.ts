// The 0.2 Gaussian mixture fields, hashing parameters, and reading 0.1
// documents with their original meaning. Reference values from scikit-learn
// (_compute_precision_cholesky, _estimate_log_gaussian_prob, murmurhash3_32).

import { describe, test, expect } from 'vitest';
import { executeClustering } from '../../src/engine/clustering.js';
import { executeHashingVectorizer } from '../../src/engine/preprocess.js';
import type { TensorData } from '../../src/engine/ops.js';
import type { Attribute, Clustering, Node, OMLEModel } from '../../src/ir.js';
import type { ResolvedModel } from '../../src/resolve.js';
import { upgradeModel } from '../../src/upgrade.js';
import { FORMAT_VERSION } from '../../src/proto_descriptor.js';

const resolved = (): ResolvedModel =>
  ({ model: { inputs: [] }, tensorIndex: new Map(), executionOrder: [], schemaNames: new Set() }) as ResolvedModel;
const tv = (data: number[], shape: number[]) =>
  ({ tensor: { type: { dtype: 'FLOAT64' as const, shape }, float64_data: data } });

// Two components, two features.
const W = [0.4, 0.6], MU = [0, 0, 3, 1];
const COV = [4, 1, 1, 3, 2, 0.3, 0.3, 1];
const U = [0.5, -0.15075567228888181, 0.0, 0.6030226891555273,
           0.7071067811865475, -0.15349335302899525, 0.0, 1.0232890201933018];
const X = new Float64Array([0.5, -0.2, 2.5, 1.5, 1.4, 0.4]);
// scikit-learn's _estimate_weighted_log_prob of the assigned component, and predict_proba.
const FULL_BEST = [-4.0035699801372315, -2.907856405445443, -3.380107714345967];
const SPH_BEST = [-3.519814978843446, -2.155555509615391, -3.9773149788434456];
const FULL_PROBA = [0.6427987862319436, 0.3572012137680562, 0.12285003682261914,
                    0.877149963177381, 0.3060901756440586, 0.6939098243559415];
const SPH_PROBA = [0.9970580622160468, 0.002941937783953163, 0.0317757756645298,
                   0.96822422433547, 0.6452536643105408, 0.354746335689459];
// Spark's GaussianMixtureModel (MultivariateGaussian's pseudo-inverse, posterior
// (eps + w * density) / sum), with a singular second covariance, from numpy.
const COV_SINGULAR = [4, 1, 1, 3, 1, 1, 1, 1];
const EIGEN_BEST = [-4.003569980137231, -2.6952762804553085, -3.300276280455309];
const EIGEN_PROBA = [0.5993977353496466, 0.4006022646503534, 0.10171672738181214,
                     0.8982832726181879, 0.28940126878746214, 0.7105987312125378];
const SPARK_EPS = 2.220446049250313e-16;

function gmm(covariances: object, type: 'FULL' | 'SPHERICAL', extra: object = {}): Clustering {
  return { gaussian_mixture: {
    weights: tv(W, [2]), means: tv(MU, [2, 2]), covariances, covariance_type: type, ...extra,
  } } as Clustering;
}

function expectScores(c: Clustering, labels: number[], best: number[], proba?: number[]) {
  const out = executeClustering(c, X, 2, 3, resolved());
  expect(Array.from(out.labels)).toEqual(labels);
  out.distances.forEach((d, i) => expect(d).toBeCloseTo(best[i]!, 10));
  expect(out.numClusters).toBe(2);
  if (proba) out.scores.forEach((p, i) => expect(p).toBeCloseTo(proba[i]!, 12));
}

describe('Gaussian mixture, 0.2 fields', () => {
  test('FULL from the covariances themselves', () =>
    expectScores(gmm(tv(COV, [2, 2, 2]), 'FULL'), [0, 1, 1], FULL_BEST, FULL_PROBA));
  test('FULL from precisions_cholesky', () =>
    expectScores(gmm({}, 'FULL', { precisions_cholesky: tv(U, [2, 2, 2]) }), [0, 1, 1], FULL_BEST, FULL_PROBA));
  test('SPHERICAL variances are [K]', () =>
    expectScores(gmm(tv([2, 0.5], [2]), 'SPHERICAL'), [0, 1, 0], SPH_BEST, SPH_PROBA));
  test("EIGEN_PSEUDO_INVERSE with probability_epsilon: Spark's, a singular covariance allowed", () =>
    expectScores(gmm(tv(COV_SINGULAR, [2, 2, 2]), 'FULL',
                     { factorization: 'EIGEN_PSEUDO_INVERSE', probability_epsilon: SPARK_EPS }),
                 [0, 1, 1], EIGEN_BEST, EIGEN_PROBA));
  test('EIGEN_PSEUDO_INVERSE agrees with Cholesky on a positive definite covariance', () => {
    const a = executeClustering(gmm(tv(COV, [2, 2, 2]), 'FULL'), X, 2, 3, resolved());
    const b = executeClustering(gmm(tv(COV, [2, 2, 2]), 'FULL', { factorization: 'EIGEN_PSEUDO_INVERSE' }),
                                X, 2, 3, resolved());
    b.scores.forEach((p, i) => expect(p).toBeCloseTo(a.scores[i]!, 12));
  });
  test('Cholesky refuses a singular covariance', () =>
    expect(() => executeClustering(gmm(tv(COV_SINGULAR, [2, 2, 2]), 'FULL'), X, 2, 3, resolved()))
      .toThrow(/positive definite/));
});

function doc(version: string, clustering: Clustering): OMLEModel {
  return { metadata: { name: 'm', format_version: version },
           nodes: [{ name: 'g', domain: 'omle.ml', op: 'Clustering', clustering } as Node] } as OMLEModel;
}
const upgraded = (m: OMLEModel) => upgradeModel(m).nodes![0]!.clustering!;

describe('0.1 documents keep their meaning', () => {
  test('FULL: covariances held the precision Cholesky factors', () =>
    expectScores(upgraded(doc('0.1.0', gmm(tv(U, [2, 2, 2]), 'FULL'))), [0, 1, 1], FULL_BEST));
  test('SPHERICAL: variances were tiled to [K, F]', () =>
    expectScores(upgraded(doc('0.1.0', gmm(tv([2, 2, 0.5, 0.5], [2, 2]), 'SPHERICAL'))), [0, 1, 0], SPH_BEST));
  test('a current document is left alone', () => {
    const m = doc(FORMAT_VERSION, gmm(tv(COV, [2, 2, 2]), 'FULL'));
    expect(upgradeModel(m)).toBe(m);
  });
  test('the input is not modified, and still declares its version', () => {
    const m = doc('0.1.0', gmm(tv(U, [2, 2, 2]), 'FULL'));
    const up = upgradeModel(m);
    expect(m.nodes![0]!.clustering!.gaussian_mixture!.precisions_cholesky).toBeUndefined();
    expect(up.metadata!.format_version).toBe('0.1.0');
  });
});

describe('HashingVectorizer', () => {
  const tokens = ['hello', 'café', '😀', 'naïve'];
  function buckets(attrs: Attribute[]): number[] {
    const td: TensorData = { dtype: 'STRING', shape: [tokens.length, 1], data: tokens } as unknown as TensorData;
    const ns = new Map<string, TensorData>([['t', td]]);
    const n = { name: 'h', op: 'HashingVectorizer', outputs: [{ name: 'out' }],
                attributes: [{ name: 'num_features', i: 16 }, ...attrs] } as unknown as Node;
    executeHashingVectorizer(n, ['t'], ns, tokens.length);
    const d = ns.get('out')!.data as Float64Array;
    return tokens.map((_, r) => Array.from(d.subarray(r * 16, r * 16 + 16)).findIndex(v => v !== 0));
  }
  test("scikit-learn's: seed 0, abs_mod", () =>
    expect(buckets([{ name: 'hash_function', s: 'murmurhash3' }, { name: 'seed', i: 0 },
                    { name: 'index_rule', s: 'abs_mod' }])).toEqual([7, 8, 6, 5]));
  test("Spark's, and a 0.1 model's (no hash_function): seed 42, non_negative_mod", () => {
    expect(buckets([{ name: 'hash_function', s: 'murmurhash3' }, { name: 'seed', i: 42 },
                    { name: 'index_rule', s: 'non_negative_mod' }])).toEqual([1, 13, 3, 2]);
    expect(buckets([])).toEqual([1, 13, 3, 2]);
  });
  test("alternate_sign: scikit-learn's HashingVectorizer(n_features=16, norm=None)", () => {
    const docs = [['the', 'cat', 'sat', 'on', 'the', 'mat'], ['emoji', 'naïve', 'café', '', '', '']];
    const td = { dtype: 'STRING', shape: [2, 6], data: docs.flat() } as unknown as TensorData;
    const ns = new Map<string, TensorData>([['t', td]]);
    const n = { name: 'h', op: 'HashingVectorizer', outputs: [{ name: 'out' }], attributes: [
      { name: 'num_features', i: 16 }, { name: 'hash_function', s: 'murmurhash3' }, { name: 'seed', i: 0 },
      { name: 'index_rule', s: 'abs_mod' }, { name: 'alternate_sign', b: true }] } as unknown as Node;
    executeHashingVectorizer(n, ['t'], ns, 2);
    expect(Array.from(ns.get('out')!.data as Float64Array)).toEqual([
      0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, -1, 0, 0, -2, 0,
      0, -1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
  });
});

describe('Clustering outputs through the engine', () => {
  test('the second output is the per-component posteriors, [N, K]', async () => {
    const { Engine } = await import('../../src/engine/executor.js');
    const model = {
      inputs: [{ name: 'x' }],
      outputs: [{ name: 'label' }, { name: 'proba' }],
      nodes: [{ name: 'g', domain: 'omle.ml', op: 'Clustering',
                inputs: [{ name: { value: 'x' } }],
                outputs: [{ name: 'label', role: 'PREDICTION' }, { name: 'proba', role: 'PROBABILITY' }],
                clustering: gmm(tv(COV, [2, 2, 2]), 'FULL') }],
    } as unknown as OMLEModel;
    const out = new Engine(model).run({ x: { dtype: 'FLOAT64', shape: [3, 2], data: Array.from(X) } });
    expect(Array.from(out['label']!.data as Float64Array)).toEqual([0, 1, 1]);
    expect(out['proba']!.shape).toEqual([3, 2]);
    (out['proba']!.data as Float64Array).forEach((p, i) => expect(p).toBeCloseTo(FULL_PROBA[i]!, 12));
  });
});
