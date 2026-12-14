// Clustering model execution for the reference engine.

import type { Clustering } from '../ir.js';
import { tensorToData } from './ops.js';
import type { ResolvedModel } from '../resolve.js';
import { resolveTensorValue } from '../resolve.js';

// labels: the assigned cluster per row. scores: [N, numClusters], the
// distance to each center (prototype) or each component's posterior
// probability (Gaussian mixture). distances: per row, the distance to the
// assigned center, or the assigned component's log(weight) + log density.
export interface ClusteringResult {
  labels: Int32Array;
  distances: Float64Array;
  scores: Float64Array;
  numClusters: number;
}

export function executeClustering(
  clustering: Clustering,
  flatInputs: Float64Array,  // [N * numFeatures]
  numFeatures: number,
  N: number,
  resolved: ResolvedModel,
): ClusteringResult {
  if (clustering.prototype) {
    return executePrototype(clustering.prototype, flatInputs, numFeatures, N, resolved);
  }
  if (clustering.gaussian_mixture) {
    return executeGMM(clustering.gaussian_mixture, flatInputs, numFeatures, N, resolved);
  }
  return { labels: new Int32Array(N), distances: new Float64Array(N),
           scores: new Float64Array(0), numClusters: 0 };
}

function executePrototype(
  proto: import('../ir.js').PrototypeClustering,
  flatInputs: Float64Array,
  numFeatures: number,
  N: number,
  resolved: ResolvedModel,
): ClusteringResult {
  const { tensorIndex } = resolved;
  const centersTensor = resolveTensorValue(proto.centers, tensorIndex);
  if (!centersTensor) throw new Error('PrototypeClustering: centers tensor is missing');
  const centersData = tensorToData(centersTensor);
  const centers = centersData.data as Float64Array;
  const numClusters = centersTensor.type?.shape?.[0] ?? 1;
  const measure = proto.distance_measure ?? 'EUCLIDEAN';

  const labels = new Int32Array(N);
  const distances = new Float64Array(N);
  const scores = new Float64Array(N * numClusters);

  for (let row = 0; row < N; row++) {
    let bestCluster = 0;
    let bestDist = Infinity;

    for (let c = 0; c < numClusters; c++) {
      const dist = computeDistance(
        flatInputs, row * numFeatures, numFeatures,
        centers, c * numFeatures,
        measure,
      );
      scores[row * numClusters + c] = dist;
      if (dist < bestDist) {
        bestDist = dist;
        bestCluster = c;
      }
    }
    labels[row] = bestCluster;
    distances[row] = bestDist;
  }
  return { labels, distances, scores, numClusters };
}

function computeDistance(
  a: Float64Array, aOffset: number,
  n: number,
  b: Float64Array, bOffset: number,
  measure: string,
): number {
  switch (measure) {
    case 'EUCLIDEAN': {
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const d = a[aOffset + i] - b[bOffset + i];
        sum += d * d;
      }
      return Math.sqrt(sum);
    }
    case 'SQUARED_EUCLIDEAN': {
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const d = a[aOffset + i] - b[bOffset + i];
        sum += d * d;
      }
      return sum;
    }
    case 'MANHATTAN': {
      let sum = 0;
      for (let i = 0; i < n; i++) sum += Math.abs(a[aOffset + i] - b[bOffset + i]);
      return sum;
    }
    case 'COSINE': {
      let dot = 0, normA = 0, normB = 0;
      for (let i = 0; i < n; i++) {
        dot += a[aOffset + i] * b[bOffset + i];
        normA += a[aOffset + i] ** 2;
        normB += b[bOffset + i] ** 2;
      }
      const denom = Math.sqrt(normA) * Math.sqrt(normB);
      return denom > 0 ? 1 - dot / denom : 1;
    }
    default: {
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const d = a[aOffset + i] - b[bOffset + i];
        sum += d * d;
      }
      return Math.sqrt(sum);
    }
  }
}

const LOG_2PI = Math.log(2 * Math.PI);

function executeGMM(
  gmm: import('../ir.js').GaussianMixtureClustering,
  flatInputs: Float64Array,
  numFeatures: number,
  N: number,
  resolved: ResolvedModel,
): ClusteringResult {
  const { tensorIndex } = resolved;
  const weightsTensor = resolveTensorValue(gmm.weights, tensorIndex);
  const meansTensor = resolveTensorValue(gmm.means, tensorIndex);
  if (!weightsTensor) throw new Error('GaussianMixtureClustering: weights tensor is missing');
  if (!meansTensor) throw new Error('GaussianMixtureClustering: means tensor is missing');
  const weights = tensorToData(weightsTensor).data as Float64Array;
  const means   = tensorToData(meansTensor).data as Float64Array;
  const K = weights.length;
  const F = numFeatures;
  const full = (gmm.covariance_type ?? 'FULL') === 'FULL' ||
               gmm.covariance_type === 'COVARIANCE_TYPE_UNSPECIFIED';
  const eigen = full && gmm.factorization === 'EIGEN_PSEUDO_INVERSE';

  // Per component, log N(x; mean, covariance) = logC[k] - 0.5 * m2, with
  //   FULL, Cholesky: U, the upper Cholesky factor of the precision
  //     (U U^T = covariance^-1), precisions_cholesky when present, else
  //     factored from the covariances; m2 = ||x U - mean U||^2,
  //     logC = -0.5 F log(2 pi) + sum(log(diag(U))).
  //   FULL, EIGEN_PSEUDO_INVERSE: Spark's MultivariateGaussian, R from the
  //     eigendecomposition; m2 = ||R (x - mean)||^2.
  //   DIAGONAL [K, F] / SPHERICAL [K]: the variances;
  //     m2 = sum((x - mean)^2 / var), logC = -0.5 (F log(2 pi) + sum(log(var))).
  let M: ArrayLike<number> = new Float64Array(0);  // U or R, [K, F, F]
  const vars = new Float64Array(K * F);
  const logC = new Float64Array(K);
  if (full) {
    const pc = eigen ? undefined : resolveTensorValue(gmm.precisions_cholesky, tensorIndex);
    if (pc) {
      M = tensorToData(pc).data as Float64Array;
    } else {
      const ct = resolveTensorValue(gmm.covariances, tensorIndex);
      if (!ct) throw new Error('GaussianMixtureClustering: covariances tensor is missing');
      const cov = tensorToData(ct).data as Float64Array;
      if (eigen) {
        const e = eigenConstants(cov, K, F);
        M = e.root;
        logC.set(e.logConst);
      } else {
        M = precisionCholesky(cov, K, F);
      }
    }
    if (!eigen) {
      for (let k = 0; k < K; k++) {
        let s = 0;
        for (let f = 0; f < F; f++) s += Math.log(M[k * F * F + f * F + f]);
        logC[k] = -0.5 * F * LOG_2PI + s;
      }
    }
  } else {
    const ct = resolveTensorValue(gmm.covariances, tensorIndex);
    if (!ct) throw new Error('GaussianMixtureClustering: covariances tensor is missing');
    const c = tensorToData(ct).data as Float64Array;
    const spherical = gmm.covariance_type === 'SPHERICAL';
    for (let k = 0; k < K; k++) {
      let s = 0;
      for (let f = 0; f < F; f++) {
        const v = spherical ? c[k] : c[k * F + f];
        vars[k * F + f] = v;
        s += Math.log(v);
      }
      logC[k] = -0.5 * (F * LOG_2PI + s);
    }
  }

  const eps = gmm.probability_epsilon;
  const spark = eps !== undefined && eps !== null;
  const labels    = new Int32Array(N);
  const distances = new Float64Array(N);
  const scores    = new Float64Array(N * K);
  const lp = new Float64Array(K);

  for (let row = 0; row < N; row++) {
    const x = row * F;
    for (let k = 0; k < K; k++) {
      const mu = k * F;
      let m2 = 0;
      if (eigen) {
        // Spark's logpdf: v = R (x - mean), then logC + (v . v) * -0.5.
        const R = k * F * F;
        for (let i = 0; i < F; i++) {
          let v = 0;
          for (let j = 0; j < F; j++) v += (flatInputs[x + j] - means[mu + j]) * M[R + i * F + j];
          m2 += v * v;
        }
      } else if (full) {
        // y = x U - mean U, U upper triangular.
        const U = k * F * F;
        for (let j = 0; j < F; j++) {
          let xu = 0, muU = 0;
          for (let i = 0; i <= j; i++) {
            xu  += flatInputs[x + i] * M[U + i * F + j];
            muU += means[mu + i] * M[U + i * F + j];
          }
          const y = xu - muU;
          m2 += y * y;
        }
      } else {
        for (let f = 0; f < F; f++) {
          const d = flatInputs[x + f] - means[mu + f];
          m2 += d * d / vars[k * F + f];
        }
      }
      lp[k] = logC[k] + m2 * -0.5;
    }
    const post = scores.subarray(row * K, (row + 1) * K);
    let best = 0;
    if (spark) {
      // Spark: (eps + w * density) / sum, in density space.
      let sum = 0;
      for (let k = 0; k < K; k++) {
        post[k] = (eps as number) + weights[k] * Math.exp(lp[k]);
        sum += post[k];
      }
      for (let k = 0; k < K; k++) {
        post[k] /= sum;
        if (post[k] > post[best]) best = k;
      }
      for (let k = 0; k < K; k++) lp[k] += Math.log(weights[k]);
    } else {
      // scikit-learn: log w + log density, then exp(v - logsumexp(v)).
      let vmax = -Infinity;
      for (let k = 0; k < K; k++) {
        lp[k] += Math.log(weights[k]);
        if (lp[k] > lp[best]) best = k;
        if (lp[k] > vmax) vmax = lp[k];
      }
      let s = 0;
      for (let k = 0; k < K; k++) s += Math.exp(lp[k] - vmax);
      const lse = vmax + Math.log(s);
      for (let k = 0; k < K; k++) post[k] = Math.exp(lp[k] - lse);
    }
    labels[row] = best;
    distances[row] = lp[best];
  }
  return { labels, distances, scores, numClusters: K };
}

// Spark's MultivariateGaussian constants for each FULL covariance, as
// omle-runtime computes them: the symmetric eigendecomposition (cyclic
// Jacobi), tol = eps * max(d) * F, R = diag(1/sqrt(d_i) for d_i > tol, else 0)
// U^T with eigenvalues ascending, and the log constant
// -0.5 * (F log(2 pi) + sum of log(d_i) over d_i > tol).
function eigenConstants(cov: ArrayLike<number>, K: number, F: number):
    { root: Float64Array; logConst: Float64Array } {
  if (cov.length !== K * F * F)
    throw new Error('GaussianMixtureClustering: FULL covariances must be [K, F, F]');
  const root = new Float64Array(K * F * F);
  const logConst = new Float64Array(K);
  const A = new Float64Array(F * F), V = new Float64Array(F * F);
  for (let c = 0; c < K; c++) {
    for (let i = 0; i < F * F; i++) A[i] = cov[c * F * F + i];
    V.fill(0);
    for (let i = 0; i < F; i++) V[i * F + i] = 1;
    for (let sweep = 0; sweep < 100; sweep++) {
      let off = 0;
      for (let p = 0; p < F; p++)
        for (let q = p + 1; q < F; q++) off += A[p * F + q] * A[p * F + q];
      if (off === 0) break;
      for (let p = 0; p < F; p++)
        for (let q = p + 1; q < F; q++) {
          const apq = A[p * F + q];
          if (apq === 0) continue;
          const theta = (A[q * F + q] - A[p * F + p]) / (2 * apq);
          const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
          const cs = 1 / Math.sqrt(t * t + 1), sn = t * cs;
          for (let r = 0; r < F; r++) {  // A = J^T A J
            const arp = A[r * F + p], arq = A[r * F + q];
            A[r * F + p] = cs * arp - sn * arq;
            A[r * F + q] = sn * arp + cs * arq;
          }
          for (let r = 0; r < F; r++) {
            const apr = A[p * F + r], aqr = A[q * F + r];
            A[p * F + r] = cs * apr - sn * aqr;
            A[q * F + r] = sn * apr + cs * aqr;
          }
          for (let r = 0; r < F; r++) {  // V = V J
            const vrp = V[r * F + p], vrq = V[r * F + q];
            V[r * F + p] = cs * vrp - sn * vrq;
            V[r * F + q] = sn * vrp + cs * vrq;
          }
        }
    }
    const order = Array.from({ length: F }, (_, i) => i)
      .sort((a, b) => A[a * F + a] - A[b * F + b]);
    let dmax = 0;
    for (let i = 0; i < F; i++) dmax = Math.max(dmax, A[i * F + i]);
    const tol = Number.EPSILON * dmax * F;
    let logPdet = 0;
    const R = c * F * F;
    for (let ii = 0; ii < F; ii++) {
      const i = order[ii];
      const d = A[i * F + i];
      if (!(d > tol)) continue;  // row stays 0
      logPdet += Math.log(d);
      const r = Math.sqrt(1 / d);
      for (let j = 0; j < F; j++) root[R + ii * F + j] = r * V[j * F + i];
    }
    logConst[c] = -0.5 * (F * LOG_2PI + logPdet);
  }
  return { root, logConst };
}

// U for each component from its covariance, as scikit-learn computes
// precisions_cholesky_: L = cholesky(cov), U = (L^-1)^T.
function precisionCholesky(cov: ArrayLike<number>, K: number, F: number): Float64Array {
  if (cov.length !== K * F * F)
    throw new Error('GaussianMixtureClustering: FULL covariances must be [K, F, F]');
  const out = new Float64Array(K * F * F);
  const L = new Float64Array(F * F), Li = new Float64Array(F * F);
  for (let c = 0; c < K; c++) {
    const S = c * F * F;
    L.fill(0);
    for (let i = 0; i < F; i++)
      for (let j = 0; j <= i; j++) {
        let s = cov[S + i * F + j];
        for (let m = 0; m < j; m++) s -= L[i * F + m] * L[j * F + m];
        if (i === j) {
          if (!(s > 0)) throw new Error('GaussianMixtureClustering: covariance is not positive definite');
          L[i * F + i] = Math.sqrt(s);
        } else {
          L[i * F + j] = s / L[j * F + j];
        }
      }
    Li.fill(0);
    for (let col = 0; col < F; col++)
      for (let i = col; i < F; i++) {
        let s = i === col ? 1 : 0;
        for (let m = col; m < i; m++) s -= L[i * F + m] * Li[m * F + col];
        Li[i * F + col] = s / L[i * F + i];
      }
    for (let i = 0; i < F; i++)
      for (let j = 0; j < F; j++) out[S + i * F + j] = Li[j * F + i];
  }
  return out;
}
