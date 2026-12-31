// Reference execution engine for OMLE models.
//
// Executes nodes in topological order, building a namespace of named TensorData values.
// Supports: Tree, TreeEnsemble, Linear, NeuralNetwork, NaiveBayes, Clustering, SVM,
//           and CompositeNode (via recursive execution).

import type { OMLEModel, Node, Tensor, VerificationCase, TensorRef, NodeOutput } from '../ir.js';
import { scalarToNumber } from '../ir.js';
import type { FieldExtraction, ResolvedModel } from '../resolve.js';
import { resolve, expandNodeInputs, resolveTensorValue } from '../resolve.js';
import type { TensorData } from './ops.js';
import { tensorToData, tensorCols, sparseToData } from './ops.js';
import { executeTree, executeTreeEnsemble } from './tree.js';
import { executeLinear } from './linear.js';
import { executeNeuralNetwork } from './nn.js';
import { executeNaiveBayes } from './naive_bayes.js';
import { executeClustering } from './clustering.js';
import { executeSVM } from './svm.js';
import { executeAnomalyDetection } from './anomaly.js';
import { computeExplain } from './explain.js';
import type { ModelExplain } from './explain.js';
import {
  executeTakeSlots, executeConcat, executeDerive,
  executeBinarizer, executeMinMaxScaler, executeMaxAbsScaler,
  executeRobustScaler, executeNormalizer,
  executeOneHotEncoder, executeBucketizer,
  executePolynomialFeatures, executePowerTransformer,
  executeQuantileTransformer, executeSplineTransformer,
  executeTruncatedSVD, executePCA, executeImputer, executeWeightedSum, executeNormContinuous,
  executeTokenizer, executeRegexTokenizer,
  executeNGram, executeStopWordsRemover, executeCountVectorizer,
  executeHashingVectorizer, executeTfIdfTransformer, executeWord2Vec,
  getMatrixCells, matchCategory,
} from './preprocess.js';
import { applyInputFeatures } from '../features.js';
import { OPERATORS } from './operators.js';

// ── Public API ────────────────────────────────────────────────────────────────

// Accepts TensorData, IR Tensor, plain number/array, or 2-D number[][] per input name.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type InferenceInput = Record<string, any>;

export interface InferenceOutput {
  [name: string]: TensorData;
}

export interface SerializedTensor {
  dtype: string;
  shape: number[];
  /** Capped at maxTensorElements (default 50) for display; null if value was not produced */
  data: (number | string | boolean)[] | null;
}

export interface StepSnapshot {
  nodeName: string;
  nodeId: string;    // "node:<name>"
  inputs: Record<string, SerializedTensor>;
  outputs: Record<string, SerializedTensor>;
  /** Warnings or caught errors during this step */
  warnings: string[];
  /** Wall-clock execution time for this node in milliseconds */
  durationMs: number;
  /** Structured model body breakdown — present for tree ensemble, linear, naive bayes, clustering */
  explain?: ModelExplain;
  /**
   * Steps for a composite node's interior, in execution order.
   *
   * Present only on a composite. A composite runs a whole subgraph, so as a
   * single step it reports the aggregate and nothing about how the result was
   * reached; these are the interior nodes, captured with the same shape so a
   * caller can drill in and replay them. Ids follow the same `node:<name>`
   * scheme, scoped to the composite's own namespace, which is how the interior
   * graph names them too.
   */
  children?: StepSnapshot[];
}

export interface SteppedResult {
  output: InferenceOutput;
  steps: StepSnapshot[];
}

export interface OutputVerifyResult {
  name: string;
  pass: boolean;
  mismatch?: string;
  maxAbsErr: number;
  maxRelErr: number;
  atol: number;
  rtol: number;
}

export interface CaseVerifyResult {
  index: number;
  pass: boolean;
  outputs: OutputVerifyResult[];
}

export interface VerifyResult {
  pass: boolean;
  cases: CaseVerifyResult[];
}

export class Engine {
  static readonly defaultTraceLimit = 50;
  private resolved: ResolvedModel;

  constructor(model: OMLEModel) {
    this.resolved = resolve(model);
  }

  run(inputs: InferenceInput): InferenceOutput {
    const { resolved } = this;
    const model = resolved.model;

    // Normalize all inputs to TensorData so downstream code always sees .shape/.data
    const namespace = new Map<string, TensorData>();
    for (const [name, val] of Object.entries(inputs)) {
      namespace.set(name, normalizeInput(val));
    }

    const N = inferBatchSize(namespace);
    applyInputFeatures(model, namespace, N);

    // Use topologically sorted order computed during resolve()
    executeNodes(resolved.executionOrder, namespace, N, resolved);

    const outputs: InferenceOutput = {};
    for (const outSpec of model.outputs ?? []) {
      const td = namespace.get(outSpec.name);
      if (td) outputs[outSpec.name] = td;
    }
    return outputs;
  }

  verify(): VerifyResult {
    const { resolved } = this;
    const model = resolved.model;
    const ver = model.verification;
    if (!ver?.cases?.length) return { pass: true, cases: [] };

    const atol = ver.tolerance?.atol != null ? scalarToNumber(ver.tolerance.atol) : 1e-6;
    const rtol = ver.tolerance?.rtol != null ? scalarToNumber(ver.tolerance.rtol) : 1e-5;

    const tensorIndex = resolved.tensorIndex;
    const modelInputs = model.inputs ?? [];

    const caseResults: CaseVerifyResult[] = [];

    for (let ci = 0; ci < ver.cases.length; ci++) {
      const vc: VerificationCase = ver.cases[ci]!;
      const inferInputs: InferenceInput = {};
      const vcInputs: TensorRef[] = vc.inputs ?? [];
      for (let i = 0; i < vcInputs.length; i++) {
        const ref: TensorRef = vcInputs[i]!;
        const entry = tensorIndex.get(ref.id);
        if (!entry?.dense) continue;
        const name = entry.dense.name ?? modelInputs[i]?.name ?? ref.id;
        inferInputs[name] = tensorToData(entry.dense);
      }

      const output = this.run(inferInputs);
      const outputResults: OutputVerifyResult[] = [];

      const vcExpected: TensorRef[] = vc.expected_outputs ?? [];
      for (let i = 0; i < vcExpected.length; i++) {
        const ref: TensorRef = vcExpected[i]!;
        const entry = tensorIndex.get(ref.id);
        if (!entry?.dense) continue;
        const outName = entry.dense.name ?? model.outputs?.[i]?.name ?? ref.id;
        const actual = output[outName];
        if (!actual) {
          outputResults.push({ name: outName, pass: false, maxAbsErr: Infinity, maxRelErr: Infinity, atol, rtol });
          continue;
        }
        const expected = tensorToData(entry.dense);
        outputResults.push({ name: outName, ...compareTensors(actual, expected, atol, rtol), atol, rtol });
      }

      const casePass = outputResults.length > 0 && outputResults.every(r => r.pass);
      caseResults.push({ index: ci, pass: casePass, outputs: outputResults });
    }

    return { pass: caseResults.every(r => r.pass), cases: caseResults };
  }

  runWithSteps(inputs: InferenceInput, options: { maxTensorElements?: number } = {}): SteppedResult {
    const limit = options.maxTensorElements ?? Engine.defaultTraceLimit;
    if (!Number.isSafeInteger(limit) || limit < 1) throw new RangeError('maxTensorElements must be a positive integer');
    const { resolved } = this;
    const model = resolved.model;

    const namespace = new Map<string, TensorData>();
    for (const [name, val] of Object.entries(inputs)) {
      namespace.set(name, normalizeInput(val));
    }
    const N = inferBatchSize(namespace);
    applyInputFeatures(model, namespace, N);
    // The top-level array is one entry per top-level node, exactly as before;
    // a composite's interior hangs off its own step as `children`.
    const steps: StepSnapshot[] = [];
    executeNodes(resolved.executionOrder, namespace, N, resolved, { steps, limit });

    const output: InferenceOutput = {};
    for (const outSpec of model.outputs ?? []) {
      const td = namespace.get(outSpec.name);
      if (td) output[outSpec.name] = td;
    }
    return { output, steps };
  }

  get model(): OMLEModel {
    return this.resolved.model;
  }
}

// ── Tensor comparison ─────────────────────────────────────────────────────────

export function compareTensors(
  actual: TensorData,
  expected: TensorData,
  atol: number,
  rtol: number,
): { pass: boolean; maxAbsErr: number; maxRelErr: number; mismatch?: string } {
  const a = actual.data;
  const e = expected.data;
  const fail = (mismatch: string) => ({ pass: false, maxAbsErr: Infinity, maxRelErr: Infinity, mismatch });
  if (a.length !== e.length) return fail(`expected ${e.length} elements, got ${a.length}`);
  let maxAbsErr = 0, maxRelErr = 0, pass = true;
  for (let i = 0; i < a.length; i++) {
    if (expected.dtype === 'STRING' || actual.dtype === 'STRING') {
      if (a[i] !== e[i]) return fail(`string mismatch at index ${i}`);
      continue;
    }
    const ai = Number(a[i]), ei = Number(e[i]);
    // Tolerances only apply to finite numbers. Missing values must coincide,
    // and infinities must have the same sign.
    if (!Number.isFinite(ai) || !Number.isFinite(ei)) {
      if (!Object.is(ai, ei)) return fail(`index ${i}: expected ${ei}, got ${ai}`);
      continue;
    }
    const absErr = Math.abs(ai - ei);
    const relErr = Math.abs(ei) > 0 ? absErr / Math.abs(ei) : absErr;
    if (absErr > maxAbsErr) maxAbsErr = absErr;
    if (relErr > maxRelErr) maxRelErr = relErr;
    if (absErr > atol + rtol * Math.abs(ei)) pass = false;
  }
  return { pass, maxAbsErr, maxRelErr };
}

// ── Input normalization ───────────────────────────────────────────────────────

function normalizeInput(val: unknown): TensorData {
  if (val === null || val === undefined) {
    return { dtype: 'FLOAT64', shape: [1], data: new Float64Array([0]) };
  }

  // Already TensorData — has .data / .shape / .dtype in internal format
  if (typeof val === 'object' && !Array.isArray(val)) {
    const obj = val as Record<string, unknown>;

    if ('data' in obj && 'shape' in obj && 'dtype' in obj) {
      const td = obj as unknown as TensorData;
      // data may be a plain number[] if the caller built this from JSON — but preserve string/bool arrays
      if (Array.isArray(td.data)) {
        if (td.dtype === 'STRING' || td.dtype === 'BOOL') return td;
        return { dtype: td.dtype, shape: td.shape, data: new Float64Array(td.data as unknown as number[]) };
      }
      return td;
    }

    // IR Tensor format (float64_data / float32_data / int32_data / …)
    if (obj['float64_data'] || obj['float32_data'] || obj['int32_data'] ||
        obj['int64_data'] || obj['string_data'] || obj['bool_data'] || obj['raw_data']) {
      return tensorToData(obj as Tensor);
    }
  }

  // Scalar
  if (typeof val === 'number') {
    return { dtype: 'FLOAT64', shape: [1], data: new Float64Array([val]) };
  }
  if (typeof val === 'boolean') {
    return { dtype: 'BOOL', shape: [1], data: [val] };
  }
  if (typeof val === 'string') {
    return { dtype: 'STRING', shape: [1], data: [val] };
  }

  if (Array.isArray(val)) {
    if (val.length === 0) return { dtype: 'FLOAT64', shape: [0], data: new Float64Array(0) };

    // 2-D array
    if (Array.isArray(val[0])) {
      const rows = val.length;
      const cols = (val[0] as unknown[]).length;
      const flat = new Float64Array(rows * cols);
      for (let r = 0; r < rows; r++) {
        const row = val[r] as number[];
        for (let c = 0; c < cols; c++) flat[r * cols + c] = row[c];
      }
      return { dtype: 'FLOAT64', shape: [rows, cols], data: flat };
    }

    // 1-D array
    const first = val[0];
    if (typeof first === 'string') return { dtype: 'STRING', shape: [val.length], data: val as string[] };
    if (typeof first === 'boolean') return { dtype: 'BOOL', shape: [val.length], data: val as boolean[] };
    return { dtype: 'FLOAT64', shape: [val.length], data: new Float64Array(val as number[]) };
  }

  return { dtype: 'FLOAT64', shape: [1], data: new Float64Array([0]) };
}

// ── Node execution ────────────────────────────────────────────────────────────

function executeNodes(
  nodes: Node[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
  record?: { steps: StepSnapshot[]; limit: number },
) {
  for (const node of nodes) {
    for (const f of resolved.fieldExtractions?.get(node) ?? [])
      namespace.set(f.name, fieldColumn(namespace.get(f.value), f, node));
    if (record) record.steps.push(snapshotNode(node, namespace, N, resolved, record.limit));
    else executeNode(node, namespace, N, resolved);
  }
}

/** One column of a value, keeping its dtype, for a field reference. */
function fieldColumn(td: TensorData | undefined, f: FieldExtraction, node: Node): TensorData {
  if (!td) throw new Error(`${node.name}: unknown input "${f.value}" for field reference "${f.name}"`);
  const rows = td.shape[0] ?? 0;
  const cols = td.shape.length <= 1 ? 1 : td.shape.slice(1).reduce((a, b) => a * b, 1);
  if (f.column < 0 || f.column >= cols)
    throw new Error(`${node.name}: field reference "${f.name}" is column ${f.column} of a value ` +
                    `with ${cols} columns`);
  if (cols === 1) return { ...td, shape: [rows] };
  const pick = <T,>(src: ArrayLike<T>, out: { [i: number]: T }) => {
    for (let r = 0; r < rows; r++) out[r] = src[r * cols + f.column]!;
    return out;
  };
  const data = td.data instanceof Float64Array
    ? pick(td.data, new Float64Array(rows)) as Float64Array
    : pick(td.data as ArrayLike<string | null | boolean>, new Array(rows)) as TensorData['data'];
  return { dtype: td.dtype, shape: [rows], data };
}

/**
 * Execute one node and capture a snapshot of it.
 *
 * Shared by runWithSteps() and by composite recursion, so stepping through a
 * subgraph goes through the same namespace setup as running it normally --
 * re-implementing the composite's aliasing here to capture its interior would
 * drift from executeComposite() the first time either changed.
 */
function snapshotNode(
  node: Node,
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
  limit: number,
): StepSnapshot {
  // A field reference's input is recorded as the value it names a column of,
  // under that value's name, as the model's node (which the viewer reads)
  // refers to it.
  const extracted = new Map((resolved.fieldExtractions?.get(node) ?? []).map(f => [f.name, f.value]));
  const inputNames = [...new Set(expandNodeInputs(node.inputs ?? []).map(n => extracted.get(n) ?? n))];
  const inputsBefore: Record<string, SerializedTensor> = {};
  for (const name of inputNames) {
    inputsBefore[name] = serializeTensor(namespace.get(name), limit);
  }

  const warnings: string[] = [];
  const children: StepSnapshot[] | undefined = node.composite ? [] : undefined;
  const t0 = performance.now();
  try {
    if (children) executeComposite(node, namespace, N, resolved, { steps: children, limit });
    else executeNode(node, namespace, N, resolved);
  } catch (e) {
    warnings.push(String(e));
  }
  const durationMs = performance.now() - t0;

  const outputsAfter: Record<string, SerializedTensor> = {};
  for (const out of node.outputs ?? []) {
    const td = namespace.get(out.name);
    outputsAfter[out.name] = serializeTensor(td, limit);
    if (!td && warnings.length === 0) warnings.push(`Output "${out.name}" was not produced`);
  }

  return {
    nodeName: node.name,
    nodeId: `node:${node.name}`,
    inputs: inputsBefore,
    outputs: outputsAfter,
    warnings,
    durationMs,
    explain: computeExplain(node, namespace, resolved),
    ...(children && children.length > 0 ? { children } : {}),
  };
}

/**
 * The precision a node's floating-point constants set (format 0.6.2): 64 when
 * any is FLOAT64, 32 when all are FLOAT32, 0 when it has none. Constants are
 * its floating-point attributes, inline tensors and tensor entries, and the
 * tensors of its structured body. Trees set their own (their thresholds round
 * the comparison) and an expression's literals their calls', so neither
 * counts here.
 */
function constantWidth(node: Node, resolved: ResolvedModel): 0 | 32 | 64 {
  if (node.tree || node.tree_ensemble || node.op === 'Derive') return 0;
  let w: 0 | 32 | 64 = 0;
  const see = (dtype: string | undefined) => {
    if (dtype === 'FLOAT64') w = 64;
    else if (dtype === 'FLOAT32' && w === 0) w = 32;
  };
  for (const a of node.attributes ?? []) {
    if (a.f32 !== undefined || a.float32s !== undefined) see('FLOAT32');
    if (a.f64 !== undefined || a.float64s !== undefined) see('FLOAT64');
    if (a.tensor) see(a.tensor.type?.dtype);
    if (a.tensor_ref) see(resolved.tensorIndex.get(a.tensor_ref.id)?.dense?.type?.dtype);
  }
  const walk = (v: unknown, depth: number) => {
    if (!v || typeof v !== 'object' || depth > 6) return;
    if (Array.isArray(v)) { for (const x of v) walk(x, depth + 1); return; }
    const o = v as Record<string, unknown>;
    if (o['tensor_ref'] && typeof o['tensor_ref'] === 'object') {
      const id = (o['tensor_ref'] as { id?: string }).id;
      if (id) see(resolved.tensorIndex.get(id)?.dense?.type?.dtype);
    }
    if ('float32_data' in o || 'float64_data' in o || 'raw_data' in o)
      see((o['type'] as { dtype?: string } | undefined)?.dtype);
    for (const [k, x] of Object.entries(o)) if (k !== 'tensor_ref') walk(x, depth + 1);
  };
  walk(node.linear ?? node.naive_bayes ?? node.neural_network ?? node.svm ??
       node.clustering ?? node.anomaly_detection, 0);
  return w;
}

function executeNode(
  node: Node,
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
) {
  if (node.composite) {
    executeComposite(node, namespace, N, resolved);
    return;
  }
  const width = constantWidth(node, resolved);
  if (width === 0) { executeNodeAt(node, namespace, N, resolved); return; }
  // Each constant sets the precision of the arithmetic it takes part in.
  // This engine computes in float64: a FLOAT32 node reads its float inputs
  // rounded to float32 and rounds its numeric results, a FLOAT64 node's
  // results are float64. The node reads a scope of its own, so the values
  // other nodes read are not changed.
  const scope = new Map(namespace);
  if (width === 32) {
    for (const name of expandNodeInputs(node.inputs ?? [])) {
      const td = namespace.get(name);
      if (td && (td.dtype === 'FLOAT64' || td.dtype === 'FLOAT32'))
        scope.set(name, { ...td, dtype: 'FLOAT32', data: Float64Array.from(td.data as ArrayLike<number>, Math.fround) });
    }
  }
  executeNodeAt(node, scope, N, resolved);
  for (const out of node.outputs ?? []) {
    const td = scope.get(out.name);
    if (!td) continue;
    if (td.dtype === 'FLOAT64' || td.dtype === 'FLOAT32') {
      namespace.set(out.name, width === 32
        ? { ...td, dtype: 'FLOAT32', data: Float64Array.from(td.data as ArrayLike<number>, Math.fround) }
        : { ...td, dtype: 'FLOAT64' });
    } else {
      namespace.set(out.name, td);
    }
  }
}

function executeNodeAt(
  node: Node,
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
) {

  // Build flat slot space from node inputs
  const inputNames = expandNodeInputs(node.inputs ?? []);
  const { flatInputs, numSlots } = buildFlatSlotSpace(inputNames, namespace, N);

  let outputData: Float64Array | null = null;
  let outputWidth = 1;

  if (node.tree) {
    outputData = executeTree(node.tree, flatInputs, numSlots, N, resolved);
    outputWidth = outputData.length / N;
  } else if (node.tree_ensemble) {
    outputData = executeTreeEnsemble(node.tree_ensemble, flatInputs, numSlots, N, resolved);
    outputWidth = outputData.length / N;
  } else if (node.linear) {
    const coeffTensor = resolveTensorValue(node.linear.coefficients, resolved.tensorIndex);
    const coeffShape = coeffTensor?.type?.shape ?? [];
    outputWidth = coeffShape.length === 2 ? (coeffShape[0] ?? 1) : 1;
    outputData = executeLinear(node.linear, flatInputs, numSlots, N, resolved);
    // A classifier without probabilities (RidgeClassifier, a Perceptron)
    // gives its raw decision values as a SCORE output: its label is d > 0
    // for two classes, else the largest (a tie to the smaller class), as
    // in omle-runtime and scikit-learn.
    const outs = node.outputs ?? [];
    const task = node.linear.task_type;
    if ((task === 'BINARY' || task === 'MULTICLASS') && outs.some(o => o.role === 'SCORE')
        && !outs.some(o => o.role === 'PROBABILITY')) {
      const K = outputWidth;
      const labels = new Float64Array(N);
      for (let row = 0; row < N; row++) {
        if (K === 1) { labels[row] = outputData[row] > 0 ? 1 : 0; continue; }
        let best = 0;
        for (let k = 1; k < K; k++) if (outputData[row * K + k] > outputData[row * K + best]) best = k;
        labels[row] = best;
      }
      (outputData as Float64Array & { labels?: Float64Array }).labels = labels;
    }
  } else if (node.neural_network) {
    const layers = node.neural_network.layers ?? [];
    const lastLayer = layers.length > 0 ? layers[layers.length - 1] : undefined;
    if (lastLayer) {
      const wTensor = resolveTensorValue(lastLayer.weights, resolved.tensorIndex);
      const wShape = wTensor?.type?.shape ?? [];
      outputWidth = wShape[0] ?? 1;
    }
    outputData = executeNeuralNetwork(node.neural_network, flatInputs, numSlots, N, resolved);
  } else if (node.naive_bayes) {
    const priorTensor = resolveTensorValue(node.naive_bayes.class_log_priors, resolved.tensorIndex);
    const priorShape = priorTensor?.type?.shape ?? [];
    outputWidth = priorShape[0] ?? 1;
    outputData = executeNaiveBayes(node.naive_bayes, flatInputs, numSlots, N, resolved);
  } else if (node.svm) {
    outputData = executeSVM(node.svm, flatInputs, numSlots, N, resolved);
    outputWidth = outputData.length / N;
  } else if (node.anomaly_detection) {
    // Returns null for the implementations this engine does not cover; the
    // node then publishes nothing rather than a wrong score.
    const score = executeAnomalyDetection(
      node.anomaly_detection, flatInputs, numSlots, N, resolved);
    if (!score) return;
    publishAnomalyOutputs(node, score, N, namespace);
    return;
  } else if (node.clustering) {
    const { labels, scores, numClusters } = executeClustering(
      node.clustering, flatInputs, numSlots, N, resolved);
    publishClusteringOutputs(node, labels, scores, numClusters, namespace, N);
    return;
  } else if (node.op === 'OrdinalEncoder' || node.op === 'ordinal_encoder' ||
             node.op === 'TargetEncoder' || node.op === 'CountEncoder' ||
             node.op === 'WOEEncoder' || node.op === 'JamesSteinEncoder' ||
             node.op === 'MEstimateEncoder' || node.op === 'QuantileEncoder' ||
             node.op === 'CatBoostEncoder' || node.op === 'LeaveOneOutEncoder') {
    executeOrdinalEncoder(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'LabelEncoder') {
    executeLabelEncoder(node, inputNames, namespace, N);
    return;
  } else if (node.op === 'StandardScaler') {
    executeStandardScaler(node, inputNames, namespace, N);
    return;
  } else if (node.op === 'SAMMEVote') {
    executeSAMMEVote(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'WeightedMedian') {
    executeWeightedMedian(node, inputNames, namespace, N);
    return;
  } else if (node.op === 'Average') {
    executeAverage(node, inputNames, namespace, N);
    return;
  } else if (node.op === 'ArgMax') {
    executeArgMax(node, inputNames, namespace, N);
    return;
  } else if (node.op === 'SoftVote') {
    executeSoftVote(node, inputNames, namespace, N);
    return;
  } else if (node.op === 'MajorityVote') {
    executeMajorityVote(node, inputNames, namespace, N);
    return;
  } else if (node.op === 'TakeSlots') {
    executeTakeSlots(node, inputNames, namespace, N);
    return;
  } else if (node.op === 'Concat') {
    executeConcat(node, inputNames, namespace, N);
    return;
  } else if (node.op === 'Derive') {
    executeDerive(node, inputNames, namespace, N);
    return;
  } else if (node.op === 'Binarizer') {
    executeBinarizer(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'MinMaxScaler') {
    executeMinMaxScaler(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'MaxAbsScaler') {
    executeMaxAbsScaler(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'RobustScaler') {
    executeRobustScaler(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'Normalizer') {
    executeNormalizer(node, inputNames, namespace, N);
    return;
  } else if (node.op === 'OneHotEncoder') {
    executeOneHotEncoder(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'Bucketizer') {
    executeBucketizer(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'PolynomialFeatures') {
    executePolynomialFeatures(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'PowerTransformer') {
    executePowerTransformer(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'QuantileTransformer') {
    executeQuantileTransformer(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'SplineTransformer') {
    executeSplineTransformer(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'TruncatedSVD') {
    executeTruncatedSVD(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'PCA') {
    executePCA(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'Imputer') {
    executeImputer(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'WeightedSum') {
    executeWeightedSum(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'NormContinuous') {
    executeNormContinuous(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'Tokenizer') {
    executeTokenizer(node, inputNames, namespace, N);
    return;
  } else if (node.op === 'RegexTokenizer') {
    executeRegexTokenizer(node, inputNames, namespace, N);
    return;
  } else if (node.op === 'NGram') {
    executeNGram(node, inputNames, namespace, N);
    return;
  } else if (node.op === 'StopWordsRemover') {
    executeStopWordsRemover(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'CountVectorizer') {
    executeCountVectorizer(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'HashingVectorizer') {
    executeHashingVectorizer(node, inputNames, namespace, N);
    return;
  } else if (node.op === 'TfIdfTransformer') {
    executeTfIdfTransformer(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'Word2Vec') {
    executeWord2Vec(node, inputNames, namespace, N, resolved);
    return;
  } else if (node.op === 'KNN') {
    executeKNN(node, inputNames, namespace, N, resolved);
    return;
  } else {
    const op = OPERATORS[node.op ?? ''];
    // An operator omle.js does not implement is an error: passing its input
    // through, as this once did, gave a wrong answer instead of none.
    if (!op) throw new Error(`${node.domain ?? ''}/${node.op ?? ''} is not implemented in omle.js`);
    op(node, inputNames, namespace, N, resolved);
    return;
  }

  if (outputData) {
    publishNumericOutputs(node, outputData, outputWidth, N, namespace);
  }
}

// ── Composite node execution ──────────────────────────────────────────────────

function executeComposite(
  node: Node,
  parentNamespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
  record?: { steps: StepSnapshot[]; limit: number },
) {
  const composite = node.composite!;
  const localNS = new Map<string, TensorData>();

  // Inherit inputs from parent namespace
  const inputNames = expandNodeInputs(node.inputs ?? []);
  for (const name of inputNames) {
    const td = parentNamespace.get(name);
    if (td) localNS.set(name, td);
  }

  // Apply input aliases
  for (const alias of composite.input_aliases ?? []) {
    const td = localNS.get(alias.from_name);
    if (td) {
      localNS.delete(alias.from_name);
      localNS.set(alias.to_name, td);
    }
  }

  // Execute internal nodes. Passing the recorder down captures nested
  // composites too, at whatever depth.
  executeNodes(composite.nodes ?? [], localNS, N, resolved, record);

  // Publish outputs back to parent
  for (const out of node.outputs ?? []) {
    let sourceName = out.name;
    for (const alias of composite.output_aliases ?? []) {
      if (alias.to_name === out.name) { sourceName = alias.from_name; break; }
    }
    const td = localNS.get(sourceName);
    if (td) parentNamespace.set(out.name, td);
  }
}

// ── OrdinalEncoder ────────────────────────────────────────────────────────────

function executeOrdinalEncoder(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const attrs = node.attributes ?? [];
  // Each table inline, or a reference to a tensor entry.
  const table = (name: string): TensorData | null => {
    const a = attrs.find(x => x.name === name);
    if (a?.tensor) return tensorToData(a.tensor);
    if (a?.tensor_ref) {
      const entry = resolved.tensorIndex.get(a.tensor_ref.id);
      if (entry?.dense) return tensorToData(entry.dense);
    }
    return null;
  };
  const catTd = table('categories');
  if (!catTd) return;

  // A null category stays null: a null input matches it, and nothing else does.
  const categories = Array.from(catTd.data as ArrayLike<unknown>, c => (c === null ? null : String(c)));
  // When offsets are absent (e.g. Spark StringIndexer single-feature), default to one feature spanning all categories.
  const offTd = table('category_offsets');
  const offsets: number[] = offTd ? Array.from(offTd.data as ArrayLike<unknown>, Number) : [0, categories.length];

  // Optional: target-encoded float values per category (e.g. CatBoost encoder)
  const encTd = table('encoded_values');
  const defTd = table('default_values');
  const encodedValues = encTd ? Float64Array.from(encTd.data as ArrayLike<number>, Number) : null;
  const defaultValues = defTd ? Float64Array.from(defTd.data as ArrayLike<number>, Number) : null;

  // The inputs' logical columns (one per [N] input, every column of an
  // [N, D] input), one category list each.
  const { cell } = getMatrixCells(inputNames, namespace);
  const numFeatures = offsets.length > 1 ? offsets.length - 1 : 1;
  // A multiclass TargetEncoder holds K values per category (encoded_values
  // [C_total, K], default_values [F, K]) and gives K columns per feature.
  const multiclass = attrs.find(a => a.name === 'target_kind')?.s === 'multiclass';
  const K = multiclass && encodedValues && categories.length
    ? Math.max(1, Math.round(encodedValues.length / categories.length)) : 1;
  const width = numFeatures * K;
  const out = new Float64Array(N * width);


  for (let fi = 0; fi < numFeatures; fi++) {
    const start = offsets[fi] ?? 0;
    const end = offsets[fi + 1] ?? categories.length;

    if (encodedValues) {
      // Category value -> its index in the table.
      const catStrMap = new Map<string | null, number>();
      const catNumMap = new Map<number, number>();
      for (let ci = start; ci < end; ci++) {
        catStrMap.set(categories[ci]!, ci);
        const n = Number(categories[ci]);
        if (categories[ci] !== null && !isNaN(n)) catNumMap.set(n, ci);
      }
      for (let row = 0; row < N; row++) {
        const raw = cell(row, fi);
        const isNumericInput = typeof raw === 'number';
        // A null string looks up the null category, never the text "null".
        const hit = isNumericInput ? catNumMap.get(raw as number)
          : catStrMap.get(raw === null || raw === undefined ? null : String(raw));
        for (let j = 0; j < K; j++) {
          out[row * width + fi * K + j] = hit === undefined
            ? (defaultValues?.[fi * K + j] ?? NaN) : encodedValues[hit * K + j]!;
        }
      }
    } else {
      const catStrMap = new Map<string | null, number>();
      const catNumMap = new Map<number, number>();
      for (let ci = start; ci < end; ci++) {
        catStrMap.set(categories[ci]!, ci - start);
        const n = Number(categories[ci]);
        if (categories[ci] !== null && !isNaN(n)) catNumMap.set(n, ci - start);
      }
      for (let row = 0; row < N; row++) {
        const raw = cell(row, fi);
        const isNumericInput = typeof raw === 'number';
        const v = isNumericInput
          ? (catNumMap.get(raw as number) ?? NaN)
          : (catStrMap.get(raw === null || raw === undefined ? null : String(raw)) ?? NaN);
        out[row * width + fi] = v;
      }
    }
  }

  // One output: every logical column (its K columns for a multiclass
  // TargetEncoder), in order.
  const output = (node.outputs ?? [])[0];
  if (output) namespace.set(output.name, { dtype: 'FLOAT64', shape: [N, width], data: out });
}

// ── LabelEncoder ─────────────────────────────────────────────────────────────

function executeLabelEncoder(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
): void {
  const attrs = node.attributes ?? [];
  const labelsAttr = attrs.find(a => a.name === 'labels');
  const offsetsAttr = attrs.find(a => a.name === 'label_offsets');
  if (!labelsAttr?.tensor || !offsetsAttr?.tensor) return;

  const labels = tensorToData(labelsAttr.tensor).data as ArrayLike<unknown>;
  const offsets = Array.from(tensorToData(offsetsAttr.tensor).data as Float64Array);

  // One output: the inputs' logical columns encoded side by side. A null
  // matches only a null label.
  const { cell, cols: numFeatures } = getMatrixCells(inputNames, namespace);
  const out = new Float64Array(N * numFeatures);
  for (let fi = 0; fi < numFeatures; fi++) {
    const start = offsets[fi] ?? 0;
    const end = offsets[fi + 1] ?? labels.length;
    for (let row = 0; row < N; row++) {
      const k = matchCategory(cell(row, fi), labels, start, end);
      out[row * numFeatures + fi] = k >= 0 ? k - start : NaN;
    }
  }
  const output = (node.outputs ?? [])[0];
  if (output) {
    namespace.set(output.name,
      { dtype: 'FLOAT64', shape: numFeatures === 1 ? [N] : [N, numFeatures], data: out });
  }
}

// ── StandardScaler ────────────────────────────────────────────────────────────

function executeStandardScaler(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
): void {
  const attrs = node.attributes ?? [];
  const meanAttr = attrs.find(a => a.name === 'mean');
  const scaleAttr = attrs.find(a => a.name === 'scale');
  if (!meanAttr?.tensor && !scaleAttr?.tensor) return;

  const meanRaw = meanAttr?.tensor ? (tensorToData(meanAttr.tensor).data as Float64Array) : null;
  const scaleRaw = scaleAttr?.tensor ? (tensorToData(scaleAttr.tensor).data as Float64Array) : null;

  // Collect all input tensors as a combined matrix [N, totalCols]
  let totalCols = 0;
  for (const name of inputNames) {
    const td = namespace.get(name);
    totalCols += td ? tensorCols(td) : 0;
  }

  const out = new Float64Array(N * totalCols);
  let colOffset = 0;
  for (const name of inputNames) {
    const td = namespace.get(name);
    if (!td) continue;
    const cols = tensorCols(td);
    const data = td.data as Float64Array;
    for (let row = 0; row < N; row++) {
      for (let c = 0; c < cols; c++) {
        const globalCol = colOffset + c;
        const mu = meanRaw?.[globalCol] ?? 0;
        const sigma = scaleRaw?.[globalCol] ?? 1;
        out[row * totalCols + globalCol] = (data[row * cols + c] - mu) / sigma;
      }
    }
    colOffset += cols;
  }

  const outputs = node.outputs ?? [];
  if (outputs.length > 0) {
    namespace.set(outputs[0].name, { dtype: 'FLOAT64', shape: [N, totalCols], data: out });
  }
}

// ── SAMMEVote ─────────────────────────────────────────────────────────────────

function executeSAMMEVote(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const attrs = node.attributes ?? [];
  const weightsAttr = attrs.find(a => a.name === 'weights');
  const nClassesAttr = attrs.find(a => a.name === 'n_classes');
  const classesAttr = attrs.find(a => a.name === 'classes');

  // classes, as the registry defines SAMMEVote: the ordered class labels the
  // inputs predict, shape [K]. A vote for a label counts at its position, and
  // the prediction is the label itself. n_classes is the older form (labels
  // 0 .. K-1), read only when classes is absent.
  let classes: number[] | null = null;
  if (classesAttr) {
    let td: TensorData | null = null;
    if (classesAttr.tensor) td = tensorToData(classesAttr.tensor);
    else if (classesAttr.tensor_ref) {
      const entry = resolved.tensorIndex.get(classesAttr.tensor_ref.id);
      if (entry?.dense) td = tensorToData(entry.dense);
    }
    if (td) {
      if (td.dtype === 'STRING') throw new Error('omle.core/SAMMEVote: string classes are not supported');
      classes = Array.from(td.data as ArrayLike<unknown>, Number);
    }
  }
  const K = classes ? classes.length : Number(nClassesAttr?.i ?? 2);
  if (K < 2) throw new Error('omle.core/SAMMEVote: needs at least two classes');
  const position = new Map<number, number>();
  if (classes) classes.forEach((c, k) => { if (!position.has(c)) position.set(c, k); });
  const positionOf = (label: number): number => {
    if (classes) return position.get(label) ?? -1;
    return Number.isInteger(label) && label >= 0 && label < K ? label : -1;
  };

  const weights: number[] = weightsAttr?.float64s ?? [];

  // SAMME discrete: each estimator contributes +alpha to predicted class, -alpha/(K-1) to others.
  // Then scores /= total_weight, prob = exp(score / (K-1)), normalize rows.
  // A label outside classes votes against every class.
  const totalWeight = weights.reduce((s, w) => s + w, 0) || 1;
  const scores = new Float64Array(N * K);
  for (let t = 0; t < inputNames.length; t++) {
    const alpha = weights[t] ?? 1;
    const td = namespace.get(inputNames[t]);
    if (!td) continue;
    const preds = td.data as ArrayLike<number>;
    for (let row = 0; row < N; row++) {
      const cls = positionOf(Number(preds[row]));
      for (let k = 0; k < K; k++) {
        scores[row * K + k] += k === cls ? alpha : -alpha / (K - 1);
      }
    }
  }

  for (let i = 0; i < scores.length; i++) scores[i] /= totalWeight;

  const factor = 1.0 / (K - 1);
  const prob = new Float64Array(N * K);
  for (let row = 0; row < N; row++) {
    let sum = 0;
    for (let k = 0; k < K; k++) {
      prob[row * K + k] = Math.exp(factor * scores[row * K + k]);
      sum += prob[row * K + k];
    }
    for (let k = 0; k < K; k++) prob[row * K + k] /= sum;
  }

  // Argmax for prediction; a tie goes to the smallest position.
  const pred = new Float64Array(N);
  for (let row = 0; row < N; row++) {
    let maxVal = -Infinity, maxIdx = 0;
    for (let k = 0; k < K; k++) {
      if (prob[row * K + k] > maxVal) { maxVal = prob[row * K + k]; maxIdx = k; }
    }
    pred[row] = classes ? classes[maxIdx] : maxIdx;
  }

  // Each output by its role; one without a role by its position in the
  // registry's order, prediction then probability. Converters before 0.6.1
  // wrote the probability first, so position alone would swap the two.
  const outputs = node.outputs ?? [];
  outputs.forEach((out, i) => {
    const role = out.role && out.role !== 'OUTPUT_ROLE_UNSPECIFIED'
      ? out.role : (i === 0 ? 'PREDICTION' : i === 1 ? 'PROBABILITY' : undefined);
    if (role === 'PROBABILITY') {
      namespace.set(out.name, { dtype: 'FLOAT64', shape: [N, K], data: prob });
    } else if (role === 'PREDICTION') {
      namespace.set(out.name, { dtype: 'FLOAT64', shape: [N], data: pred });
    }
  });
}

// ── WeightedMedian ────────────────────────────────────────────────────────────

function executeWeightedMedian(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
): void {
  const attrs = node.attributes ?? [];
  const weightsAttr = attrs.find(a => a.name === 'weights');
  const weights: number[] = weightsAttr?.float64s ?? [];

  const pred = new Float64Array(N);

  for (let row = 0; row < N; row++) {
    // Collect (value, weight) pairs
    const pairs: { v: number; w: number }[] = [];
    for (let t = 0; t < inputNames.length; t++) {
      const td = namespace.get(inputNames[t]);
      if (!td) continue;
      const v = (td.data as Float64Array)[row];
      const w = weights[t] ?? 1;
      pairs.push({ v, w });
    }

    // Sort by value
    pairs.sort((a, b) => a.v - b.v);

    // Find weighted median: smallest index where cumulative weight >= totalWeight/2
    const totalWeight = pairs.reduce((s, p) => s + p.w, 0);
    let cumW = 0;
    let medianVal = pairs[0]?.v ?? 0;
    for (const { v, w } of pairs) {
      cumW += w;
      if (cumW >= totalWeight / 2) {
        medianVal = v;
        break;
      }
    }
    pred[row] = medianVal;
  }

  for (const out of node.outputs ?? []) {
    namespace.set(out.name, { dtype: 'FLOAT64', shape: [N], data: pred });
  }
}

// ── Average ───────────────────────────────────────────────────────────────────

function executeAverage(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
): void {
  const inputs = inputNames.map(n => namespace.get(n)).filter(Boolean) as TensorData[];
  if (inputs.length === 0) return;
  const width = inputs[0].shape.length >= 2 ? (inputs[0].shape[inputs[0].shape.length - 1] ?? 1) : 1;
  const avg = new Float64Array(N * width);
  for (const td of inputs) {
    const d = td.data as Float64Array;
    for (let i = 0; i < avg.length; i++) avg[i] += d[i] ?? 0;
  }
  for (let i = 0; i < avg.length; i++) avg[i] /= inputs.length;
  const outputs = node.outputs ?? [];
  for (const out of outputs) {
    namespace.set(out.name, {
      dtype: 'FLOAT64',
      shape: width > 1 ? [N, width] : [N],
      data: avg,
    });
  }
}

// ── ArgMax ────────────────────────────────────────────────────────────────────

function executeArgMax(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
): void {
  const td = namespace.get(inputNames[0]);
  if (!td) return;
  const src = td.data as Float64Array;
  const cols = td.shape.length >= 2 ? td.shape[td.shape.length - 1] : 1;
  const out = new Float64Array(N);
  for (let row = 0; row < N; row++) {
    let maxVal = -Infinity, maxIdx = 0;
    for (let c = 0; c < cols; c++) {
      const v = src[row * cols + c];
      if (v > maxVal) { maxVal = v; maxIdx = c; }
    }
    out[row] = maxIdx;
  }
  const outName = node.outputs?.[0]?.name;
  if (outName) namespace.set(outName, { dtype: 'FLOAT64', shape: [N], data: out });
}

// ── SoftVote ──────────────────────────────────────────────────────────────────

function executeSoftVote(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
): void {
  const normalizeRows = node.attributes?.find(a => a.name === 'normalize_rows')?.b ?? false;

  const inputs = inputNames.map(n => namespace.get(n)).filter(Boolean) as TensorData[];
  if (inputs.length === 0) return;
  // Each input's weight (1 when absent), as omle-runtime applies them: the
  // weighted average, or each stacked column times its weight.
  const weights = [...(node.attributes?.find(a => a.name === 'weights')?.float64s ?? [])].map(Number);
  while (weights.length < inputs.length) weights.push(1);
  const colsPerInput = inputs.map(td => (td.shape.length >= 2 ? td.shape[td.shape.length - 1] : 1));
  const allSameWidth = colsPerInput.every(c => c === colsPerInput[0]);

  let prob: Float64Array;
  let cols: number;

  if (normalizeRows) {
    // OvR multiclass: stack single-column inputs into N×K, then normalize each row.
    cols = colsPerInput.reduce((a, b) => a + b, 0);
    const raw = new Float64Array(N * cols);
    let colOffset = 0;
    for (let ii = 0; ii < inputs.length; ii++) {
      const k = colsPerInput[ii];
      const src = inputs[ii].data as Float64Array;
      for (let row = 0; row < N; row++) {
        for (let c = 0; c < k; c++) raw[row * cols + colOffset + c] = weights[ii]! * src[row * k + c]!;
      }
      colOffset += k;
    }
    prob = new Float64Array(N * cols);
    for (let row = 0; row < N; row++) {
      let sum = 0;
      for (let k = 0; k < cols; k++) sum += raw[row * cols + k];
      for (let k = 0; k < cols; k++) {
        prob[row * cols + k] = sum > 0 ? raw[row * cols + k] / sum : 1 / cols;
      }
    }
  } else if (allSameWidth && inputs.length > 1) {
    // VotingClassifier soft: average per-class probabilities across all classifiers.
    cols = colsPerInput[0];
    prob = new Float64Array(N * cols);
    inputs.forEach((td, k) => {
      const src = td.data as Float64Array;
      for (let i = 0; i < N * cols; i++) prob[i] = prob[i]! + weights[k]! * src[i]!;
    });
    const total = weights.slice(0, inputs.length).reduce((a, b) => a + b, 0) || 1;
    for (let i = 0; i < prob.length; i++) prob[i] = prob[i]! / total;
  } else {
    // Single input (or unequal widths): concatenate and pass through.
    cols = colsPerInput.reduce((a, b) => a + b, 0);
    prob = new Float64Array(N * cols);
    let colOffset = 0;
    for (let ii = 0; ii < inputs.length; ii++) {
      const k = colsPerInput[ii];
      const src = inputs[ii].data as Float64Array;
      for (let row = 0; row < N; row++) {
        for (let c = 0; c < k; c++) prob[row * cols + colOffset + c] = src[row * k + c];
      }
      colOffset += k;
    }
  }

  const pred = new Float64Array(N);
  for (let row = 0; row < N; row++) {
    let maxVal = -Infinity, maxIdx = 0;
    for (let k = 0; k < cols; k++) {
      if (prob[row * cols + k] > maxVal) { maxVal = prob[row * cols + k]; maxIdx = k; }
    }
    pred[row] = maxIdx;
  }

  // As omle-runtime: the first output is the probabilities, a second the
  // label, whatever their roles (a role names one when it is given).
  (node.outputs ?? []).forEach((out, i) => {
    const isLabel = out.role === 'PREDICTION' || (out.role !== 'PROBABILITY' && i === 1);
    namespace.set(out.name, isLabel
      ? { dtype: 'FLOAT64', shape: [N], data: pred }
      : { dtype: 'FLOAT64', shape: [N, cols], data: prob });
  });
}

// ── MajorityVote ──────────────────────────────────────────────────────────────

function executeMajorityVote(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
): void {
  const pred = new Float64Array(N);
  for (let row = 0; row < N; row++) {
    const counts = new Map<number, number>();
    for (const name of inputNames) {
      const td = namespace.get(name);
      if (!td) continue;
      const label = Math.round((td.data as Float64Array)[row]);
      counts.set(label, (counts.get(label) ?? 0) + 1);
    }
    let bestLabel = 0, bestCount = 0;
    for (const [label, count] of counts) {
      if (count > bestCount || (count === bestCount && label < bestLabel)) {
        bestCount = count; bestLabel = label;
      }
    }
    pred[row] = bestLabel;
  }

  for (const out of node.outputs ?? []) {
    namespace.set(out.name, { dtype: 'FLOAT64', shape: [N], data: pred });
  }
}

// ── KNN ───────────────────────────────────────────────────────────────────────

function executeKNN(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const attrs = node.attributes ?? [];
  function attr(name: string) { return attrs.find(a => a.name === name); }
  function attrTd(name: string): TensorData | null {
    const a = attr(name);
    if (!a) return null;
    if (a.tensor) return tensorToData(a.tensor);
    if (a.tensor_ref) {
      const entry = resolved.tensorIndex.get(a.tensor_ref.id);
      if (entry?.dense) return tensorToData(entry.dense);
      if (entry?.sparse) return sparseToData(entry.sparse);
    }
    return null;
  }

  const trainFeatTd = attrTd('train_features');
  const trainTargTd = attrTd('train_targets');
  if (!trainFeatTd || !trainTargTd) return;

  // task_type is the spec's name; task ("regression" / "classification") is
  // what models written before it carry.
  const task        = attr('task_type')?.s ?? attr('task')?.s ?? 'classification';
  const isClassify  = task !== 'regression';
  const weights     = attr('weights')?.s ?? 'uniform';
  // "k_neighbors" is the spec's name, "knn" the older one.
  const isRadius    = attr('neighbor_mode')?.s === 'radius';
  const metric      = attr('metric')?.s ?? 'euclidean';
  const radius      = attr('radius')?.f64 ?? attr('radius')?.f32 ?? 1.0;
  const k           = Number(attr('n_neighbors')?.i ?? 5);
  const nClasses    = Number(attr('n_classes')?.i ?? 2);
  const outlierTd   = attrTd('outlier_label');
  const emptyPolicy = attr('empty_neighbor_policy')?.s ?? 'error';
  const defaultTd   = attrTd('default_target');
  if (!['euclidean', 'manhattan', 'minkowski', 'chebyshev', 'cosine'].includes(metric))
    throw new Error(`KNN: metric '${metric}' is not supported`);
  if (weights !== 'uniform' && weights !== 'distance')
    throw new Error('KNN: weights must be uniform or distance');

  // Minkowski p: metric_param_names / metric_param_values, or the older "p".
  let p = attr('p')?.f64 ?? attr('p')?.f32 ?? 2;
  const paramNames = attr('metric_param_names')?.strings ?? [];
  const paramVals = attrTd('metric_param_values');
  paramNames.forEach((name, i) => {
    if (name === 'p' && paramVals) p = Number((paramVals.data as ArrayLike<number>)[i]);
  });

  const nTrain  = trainFeatTd.shape[0];
  const nFeat   = trainFeatTd.shape.length >= 2 ? trainFeatTd.shape[1] : 1;
  const trainX  = trainFeatTd.data as Float64Array;
  const trainY  = trainTargTd.data as ArrayLike<number>;
  // A regressor's targets are [M] or [M, T]: one output column per target.
  const T = !isClassify && trainTargTd.shape.length >= 2 ? trainTargTd.shape[1] : 1;

  const queryTd = namespace.get(inputNames[0]);
  if (!queryTd) return;
  const queryX = queryTd.data as Float64Array;

  function distance(ai: number, bi: number): number {
    const q = ai * nFeat, t = bi * nFeat;
    if (metric === 'chebyshev') {
      let m = 0;
      for (let f = 0; f < nFeat; f++) m = Math.max(m, Math.abs(queryX[q + f] - trainX[t + f]));
      return m;
    }
    if (metric === 'cosine') {
      let dot = 0, nq = 0, nt = 0;
      for (let f = 0; f < nFeat; f++) {
        dot += queryX[q + f] * trainX[t + f]; nq += queryX[q + f] ** 2; nt += trainX[t + f] ** 2;
      }
      const denom = Math.sqrt(nq) * Math.sqrt(nt);
      return denom > 0 ? 1 - dot / denom : 1;
    }
    const pp = metric === 'manhattan' ? 1 : metric === 'euclidean' ? 2 : p;
    let sum = 0;
    if (pp === 1) { for (let f = 0; f < nFeat; f++) sum += Math.abs(queryX[q + f] - trainX[t + f]); return sum; }
    if (pp === 2) {
      for (let f = 0; f < nFeat; f++) { const d = queryX[q + f] - trainX[t + f]; sum += d * d; }
      return Math.sqrt(sum);
    }
    for (let f = 0; f < nFeat; f++) sum += Math.abs(queryX[q + f] - trainX[t + f]) ** pp;
    return sum ** (1 / pp);
  }

  const predOut = new Float64Array(N * T);
  const probOut = isClassify ? new Float64Array(N * nClasses) : null;

  for (let row = 0; row < N; row++) {
    let dists: { d: number; idx: number }[] = [];
    for (let t = 0; t < nTrain; t++) {
      const d = distance(row, t);
      if (!isRadius || d <= radius) dists.push({ d, idx: t });
    }
    dists.sort((a, b) => a.d - b.d || a.idx - b.idx);
    if (!isRadius) dists = dists.slice(0, Math.min(k, nTrain));

    if (dists.length === 0) {
      if (isClassify && outlierTd) {
        const label = Number((outlierTd.data as ArrayLike<number>)[0]);
        predOut[row] = label;
        if (probOut && label >= 0 && label < nClasses) probOut[row * nClasses + label] = 1;
        continue;
      }
      if (emptyPolicy === 'default_value' && defaultTd) {
        const dv = defaultTd.data as ArrayLike<number>;
        for (let t = 0; t < T; t++) predOut[row * T + t] = Number(dv[Math.min(t, dv.length - 1)]);
        if (probOut) probOut.fill(NaN, row * nClasses, (row + 1) * nClasses);
        continue;
      }
      throw new Error('KNN: a row has no neighbour within the radius');
    }

    // scikit-learn's weights: 1/d, except that a row with a neighbour at
    // distance 0 weighs those neighbours 1 and the others 0.
    const anyZero = weights === 'distance' && dists.some(x => x.d === 0);
    const w = dists.map(x => weights !== 'distance' ? 1 : anyZero ? (x.d === 0 ? 1 : 0) : 1 / x.d);

    if (isClassify) {
      const votes = new Map<number, number>();
      let total = 0;
      dists.forEach(({ idx }, j) => {
        const c = Math.round(Number(trainY[idx]));
        votes.set(c, (votes.get(c) ?? 0) + w[j]!);
        total += w[j]!;
      });
      let best = Infinity, bestW = -Infinity;
      for (const [c, cw] of votes) if (cw > bestW || (cw === bestW && c < best)) { best = c; bestW = cw; }
      predOut[row] = best;
      if (probOut) for (let c = 0; c < nClasses; c++)
        probOut[row * nClasses + c] = total > 0 ? (votes.get(c) ?? 0) / total : 0;
    } else {
      const den = w.reduce((a, b) => a + b, 0);
      for (let t = 0; t < T; t++) {
        let num = 0;
        dists.forEach(({ idx }, j) => { num += w[j]! * Number(trainY[idx * T + t]); });
        predOut[row * T + t] = weights === 'distance' ? num / den : num / dists.length;
      }
    }
  }

  for (const out of node.outputs ?? []) {
    if (out.role === 'PROBABILITY' && probOut) {
      namespace.set(out.name, { dtype: 'FLOAT64', shape: [N, nClasses], data: probOut });
    } else if (out.role !== 'PROBABILITY') {
      // The prediction, whatever its role (an INTERMEDIATE feeding a graph too).
      namespace.set(out.name, { dtype: 'FLOAT64', shape: T > 1 ? [N, T] : [N], data: predOut });
    }
  }
}

// ── Slot space builder ────────────────────────────────────────────────────────

function buildFlatSlotSpace(
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
): { flatInputs: Float64Array; numSlots: number } {
  // Count total slots
  let numSlots = 0;
  for (const name of inputNames) {
    const td = namespace.get(name);
    numSlots += td ? tensorCols(td) : 0;
  }

  const flatInputs = new Float64Array(N * numSlots);
  let slotOffset = 0;

  for (const name of inputNames) {
    const td = namespace.get(name);
    if (!td) continue;
    const cols = tensorCols(td);
    const data = td.data as Float64Array;
    for (let row = 0; row < N; row++) {
      for (let col = 0; col < cols; col++) {
        flatInputs[row * numSlots + slotOffset + col] = data[row * cols + col];
      }
    }
    slotOffset += cols;
  }

  return { flatInputs, numSlots };
}

// ── Output publishing ─────────────────────────────────────────────────────────

// The omle.ml/AnomalyDetection contract, as omle-runtime maps it: an output
// whose role is PREDICTION or whose name says prediction is +1 (inlier) or -1
// (the decision value below 0); one whose name says decision is the score
// less the detector's offset; any other the score itself.
function publishAnomalyOutputs(
  node: Node, score: Float64Array, N: number, namespace: Map<string, TensorData>,
) {
  const ad = node.anomaly_detection!;
  const variant = ad.isolation_forest ?? ad.one_class_svm ?? ad.linear_one_class_svm
    ?? ad.local_outlier_factor ?? ad.elliptic_envelope;
  const offsetScalar = (variant as { offset?: Parameters<typeof scalarToNumber>[0] } | undefined)?.offset
    ?? ad.threshold;
  const offset = offsetScalar != null ? scalarToNumber(offsetScalar) : 0;
  const outputs = node.outputs?.length ? node.outputs : [{ name: 'score' } as NodeOutput];
  for (const out of outputs) {
    let data = score;
    if (out.role === 'PREDICTION' || out.name.includes('prediction')) {
      data = score.map(v => (v - offset >= 0 ? 1 : -1));
    } else if (out.name.includes('decision')) {
      data = score.map(v => v - offset);
    }
    namespace.set(out.name, { dtype: 'FLOAT64', shape: [N], data });
  }
}

function publishNumericOutputs(
  node: Node,
  outputData: Float64Array,
  outputWidth: number,
  N: number,
  namespace: Map<string, TensorData>,
) {
  const outputs = node.outputs ?? [];

  if (outputs.length === 1) {
    // Expand binary scalar probability to [N, 2] so downstream TakeSlots/ArgMax work correctly.
    if (outputs[0].role === 'PROBABILITY' && outputWidth === 1) {
      const expanded = new Float64Array(N * 2);
      for (let row = 0; row < N; row++) {
        expanded[row * 2] = 1 - outputData[row];
        expanded[row * 2 + 1] = outputData[row];
      }
      namespace.set(outputs[0].name, { dtype: 'FLOAT64', shape: [N, 2], data: expanded });
      return;
    }
    namespace.set(outputs[0].name, {
      dtype: 'FLOAT64',
      shape: outputWidth > 1 ? [N, outputWidth] : [N],
      data: outputData,
    });
    return;
  }

  // When a PROBABILITY output is present, outputData contains post-transform
  // probabilities. PREDICTION must be derived (argmax or 0.5 threshold).
  const hasProbOutput = outputs.some(o => o.role === 'PROBABILITY');

  // Binary classification: scalar probability → expand to [1-p, p] two-column
  // output; a raw decision value (an SVM without Platt) stays one column.
  const raw = (outputData as Float64Array & { rawScores?: boolean }).rawScores;
  const isBinaryScalar = hasProbOutput && outputWidth === 1 && !raw;
  let probData = outputData;
  let probWidth = outputWidth;
  if (isBinaryScalar) {
    probData = new Float64Array(N * 2);
    for (let row = 0; row < N; row++) {
      probData[row * 2] = 1 - outputData[row];
      probData[row * 2 + 1] = outputData[row];
    }
    probWidth = 2;
  }

  // A model whose label is not its highest score (a one-vs-one SVM's vote)
  // carries the labels with its scores.
  const labels = (outputData as Float64Array & { labels?: Float64Array }).labels;
  for (const out of outputs) {
    if (out.role === 'PREDICTION' && labels) {
      namespace.set(out.name, { dtype: 'FLOAT64', shape: [N], data: labels });
    } else if (out.role === 'PREDICTION' && hasProbOutput) {
      const pred = new Float64Array(N);
      for (let row = 0; row < N; row++) {
        let maxVal = -Infinity, maxIdx = 0;
        for (let k = 0; k < probWidth; k++) {
          const v = probData[row * probWidth + k];
          if (v > maxVal) { maxVal = v; maxIdx = k; }
        }
        pred[row] = maxIdx;
      }
      namespace.set(out.name, { dtype: 'FLOAT64', shape: [N], data: pred });
    } else if (out.role === 'PROBABILITY') {
      namespace.set(out.name, {
        dtype: 'FLOAT64',
        shape: [N, probWidth],
        data: probData,
      });
    } else {
      // SCORE / CONFIDENCE / no role: pass raw output as-is
      namespace.set(out.name, {
        dtype: 'FLOAT64',
        shape: outputWidth > 1 ? [N, outputWidth] : [N],
        data: outputData,
      });
    }
  }
}

// The first output is the assigned cluster, [N]; a second output is the
// per-cluster scores, [N, numClusters]: distances to each center, or each
// mixture component's posterior probability.
function publishClusteringOutputs(
  node: Node,
  labels: Int32Array,
  scores: Float64Array,
  numClusters: number,
  namespace: Map<string, TensorData>,
  N: number,
) {
  const outputs = node.outputs ?? [];
  outputs.forEach((out, i) => {
    if (i === 0) {
      const data = new Float64Array(labels.length);
      for (let r = 0; r < labels.length; r++) data[r] = labels[r];
      namespace.set(out.name, { dtype: 'FLOAT64', shape: [N], data });
    } else if (i === 1) {
      namespace.set(out.name, { dtype: 'FLOAT64', shape: [N, numClusters], data: scores });
    }
  });
}

// ── Helpers ───────────────────────────────────────────────────────────────────

function serializeTensor(td: TensorData | undefined, max: number): SerializedTensor {
  if (!td) return { dtype: 'FLOAT64', shape: [], data: null };
  const raw = td.data;
  let data: (number | string | boolean)[];
  if (raw instanceof Float64Array) {
    data = Array.from(raw.subarray(0, max));
  } else {
    data = (raw as (string | boolean)[]).slice(0, max);
  }
  return { dtype: td.dtype, shape: td.shape, data };
}

function inferBatchSize(namespace: Map<string, TensorData>): number {
  for (const td of namespace.values()) {
    if (td.shape.length > 0 && td.shape[0] > 0) return td.shape[0];
  }
  return 1;
}

export { resolve };
