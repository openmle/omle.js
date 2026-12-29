// Linear model execution for the reference engine.

import type { Linear } from '../ir.js';
import { applyPostTransform, matmulBias, tensorToData } from './ops.js';
import type { ResolvedModel } from '../resolve.js';
import { resolveTensorValue } from '../resolve.js';

// Linear: score = X @ coeff^T + intercept, then post_transform
export function executeLinear(
  linear: Linear,
  flatInputs: Float64Array,  // [N * numSlots]
  numSlots: number,
  N: number,
  resolved: ResolvedModel,
): Float64Array {
  const { tensorIndex } = resolved;

  const coeffTensor = resolveTensorValue(linear.coefficients, tensorIndex);
  if (!coeffTensor) throw new Error('Linear: coefficients tensor is missing');
  const coeffData = tensorToData(coeffTensor);
  const coeffArr = coeffData.data as Float64Array;
  const coeffShape = coeffTensor.type?.shape ?? [];

  // Determine output width
  let outWidth: number;
  let weights: Float64Array;

  if (coeffShape.length === 2) {
    // [outWidth, numSlots] — multiclass or multi-output
    outWidth = coeffShape[0];
    weights = coeffArr;
  } else {
    // [numSlots] — single output
    outWidth = 1;
    weights = coeffArr;
  }

  // Build bias
  let bias: Float64Array | null = null;
  if (linear.intercept) {
    const interceptTensor = resolveTensorValue(linear.intercept, tensorIndex);
    if (interceptTensor) bias = tensorToData(interceptTensor).data as Float64Array;
  }

  const scores = matmulBias(flatInputs, N, numSlots, weights, outWidth, bias);
  const out = applyPostTransform(scores, linear.post_transform, outWidth) as
    Float64Array & { labels?: Float64Array };
  // A multiclass modified Huber's label is the largest decision value, not the
  // largest probability: clipping ties the probabilities of every class whose
  // value is 1 or more (omle-runtime does the same).
  if (linear.post_transform === 'MODIFIED_HUBER' && outWidth > 1) {
    const labels = new Float64Array(N);
    for (let row = 0; row < N; row++) {
      let best = 0;
      for (let k = 1; k < outWidth; k++) {
        if (scores[row * outWidth + k] > scores[row * outWidth + best]) best = k;
      }
      labels[row] = best;
    }
    out.labels = labels;
  }
  return out;
}
