// Reading documents written for an older MINOR of the format.
//
// A model declaring an older MINOR of this MAJOR keeps its original meaning.
// Where a later MINOR changed what a field means, the document is rewritten into
// its equivalent in the current format, so the engine only ever sees the current
// format. The same steps as omle/_upgrade.py and omle-runtime's loader.

import type { Node, OMLEModel, TensorEntry, TensorValue } from './ir.js';
import { resolveTensorValue } from './resolve.js';
import { tensorToData } from './engine/ops.js';
import { FORMAT_VERSION } from './proto_descriptor.js';
import { parseFormatVersion } from './validate.js';

function walk(nodes: Node[] | undefined, fn: (n: Node) => void): void {
  for (const n of nodes ?? []) {
    fn(n);
    walk(n.composite?.nodes, fn);
  }
}

// 0.1 -> 0.2. GaussianMixtureClustering.covariances held each component's
// precision Cholesky factor for FULL (tied written as FULL), which 0.2 keeps in
// precisions_cholesky, and for SPHERICAL each variance repeated across the
// features, [K, F] where 0.2 has [K]. HashingVectorizer without hash_function
// meant MurmurHash3, seed 42, non-negative remainder.
function upgrade_0_1_to_0_2(model: OMLEModel): void {
  const index = new Map<string, TensorEntry>();
  for (const e of model.tensor_entries ?? []) if (e.id) index.set(e.id, e);
  const numbers = (tv: TensorValue | undefined): ArrayLike<number> => {
    const t = resolveTensorValue(tv, index);
    return t ? (tensorToData(t).data as ArrayLike<number>) : [];
  };
  walk(model.nodes, n => {
    const gm = n.clustering?.gaussian_mixture;
    if (gm) {
      const type = gm.covariance_type ?? 'FULL';
      if (type === 'SPHERICAL') {
        const tiled = numbers(gm.covariances);
        const k = numbers(gm.weights).length;
        if (k && tiled.length > k && tiled.length % k === 0) {
          const f = tiled.length / k;
          gm.covariances = { tensor: {
            type: { dtype: 'FLOAT64', shape: [k] },
            float64_data: Array.from({ length: k }, (_, c) => tiled[c * f]!),
          } } as TensorValue;
        }
      } else if (type !== 'DIAGONAL' && !gm.precisions_cholesky && gm.covariances) {
        gm.precisions_cholesky = gm.covariances;
        gm.covariances = {};
      }
    }
    if (n.op === 'HashingVectorizer') {
      const attrs = (n.attributes ??= []);
      const has = (name: string) => attrs.some(a => a.name === name);
      if (!has('hash_function')) {
        attrs.push({ name: 'hash_function', s: 'murmurhash3' });
        if (!has('seed')) attrs.push({ name: 'seed', i: 42 });
        if (!has('index_rule')) attrs.push({ name: 'index_rule', s: 'non_negative_mod' });
      }
    }
  });
}

/**
 * `model` in the current format, keeping its meaning: the model itself when it
 * already declares the current MINOR (or no version, or one this library does
 * not read), else an upgraded copy, which still declares its original version.
 */
export function upgradeModel(model: OMLEModel): OMLEModel {
  const v = parseFormatVersion(model.metadata?.format_version ?? '');
  const cur = parseFormatVersion(FORMAT_VERSION)!;
  if (!v || v[0] !== cur[0] || v[1] >= cur[1]) return model;
  const out = structuredClone(model);
  if (v[0] === 0 && v[1] < 2) upgrade_0_1_to_0_2(out);
  return out;
}
