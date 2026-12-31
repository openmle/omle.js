// Operators of the omle.core, omle.feature, omle.ml and omle.text registries
// that have no structured body, each as the registry specifies it and as
// omle-runtime computes it. A note marks where the specification leaves a
// choice open and the runtime's choice is followed.

import type { Attribute, Node } from '../ir.js';
import type { ResolvedModel } from '../resolve.js';
import type { TensorData } from './ops.js';
import { tensorCols, tensorToData, sparseToData } from './ops.js';
import { murmur3Hash } from './preprocess.js';

type NS = Map<string, TensorData>;
type Cell = number | string;
type OpFn = (node: Node, inputNames: string[], ns: NS, N: number, resolved: ResolvedModel) => void;

// ── Attributes ────────────────────────────────────────────────────────────────

const attr = (node: Node, name: string): Attribute | undefined =>
  (node.attributes ?? []).find(a => a.name === name);

function num(node: Node, name: string, def: number): number {
  const a = attr(node, name);
  return a?.f64 ?? a?.f32 ?? a?.i ?? def;
}
const str = (node: Node, name: string, def: string): string => attr(node, name)?.s ?? def;
const bool = (node: Node, name: string, def: boolean): boolean => attr(node, name)?.b ?? def;

/** A scalar attribute (number or string), or undefined when absent. */
function scalar(node: Node, name: string): Cell | undefined {
  const a = attr(node, name);
  if (!a) return undefined;
  return a.f64 ?? a.f32 ?? a.i ?? a.s ?? (a.b === undefined ? undefined : a.b ? 1 : 0);
}

function tensorOf(a: Attribute | undefined, resolved: ResolvedModel): TensorData | null {
  if (!a) return null;
  if (a.tensor) return tensorToData(a.tensor);
  if (a.tensor_ref) {
    const e = resolved.tensorIndex.get(a.tensor_ref.id);
    if (e?.dense) return tensorToData(e.dense);
    if (e?.sparse) return sparseToData(e.sparse);
  }
  return null;
}

/** A tensor-like attribute's values, flat: a tensor, or an inline list. */
function list(node: Node, name: string, resolved: ResolvedModel): (Cell | null)[] | null {
  const a = attr(node, name);
  if (!a) return null;
  const t = tensorOf(a, resolved);
  if (t) return Array.from(t.data as ArrayLike<Cell | boolean>, v => typeof v === 'boolean' ? (v ? 1 : 0) : v);
  const l = a.float64s ?? a.float32s ?? a.ints ?? a.strings ?? a.bools?.map(b => (b ? 1 : 0));
  if (l) return l;
  const s = a.f64 ?? a.f32 ?? a.i ?? a.s;
  return s === undefined ? null : [s];
}

function nums(node: Node, name: string, resolved: ResolvedModel): number[] | null {
  const l = list(node, name, resolved);
  return l ? l.map(Number) : null;
}

/** A matrix attribute: [rows, cols] from its tensor shape. */
function matrix(node: Node, name: string, resolved: ResolvedModel): { m: Float64Array; rows: number; cols: number } | null {
  const t = tensorOf(attr(node, name), resolved);
  if (!t) return null;
  const m = Float64Array.from(t.data as ArrayLike<number>, Number);
  const rows = t.shape.length >= 2 ? t.shape[0]! : 1;
  return { m, rows, cols: rows > 0 ? m.length / rows : 0 };
}

function need<T>(v: T | null | undefined, node: Node, what: string): T {
  if (v === null || v === undefined) throw new Error(`${node.domain ?? ''}/${node.op}: ${what} is required`);
  return v;
}

// ── Inputs ────────────────────────────────────────────────────────────────────

/** The logical columns of the inputs, in order, each readable by row. */
interface Column { td: TensorData; col: number; cols: number }

function columns(inputNames: string[], ns: NS): Column[] {
  const out: Column[] = [];
  for (const name of inputNames) {
    const td = ns.get(name);
    if (!td) throw new Error(`input "${name}" is missing`);
    const cols = tensorCols(td);
    for (let c = 0; c < cols; c++) out.push({ td, col: c, cols });
  }
  return out;
}

function cellOf(c: Column, row: number): Cell | null {
  const v = (c.td.data as ArrayLike<unknown>)[row * c.cols + c.col];
  if (v === null || v === undefined) return null;
  if (typeof v === 'string') return v;
  if (typeof v === 'boolean') return v ? 1 : 0;
  return Number(v);
}

/** The inputs as one [N, F] float64 matrix, columns concatenated. */
function dense(inputNames: string[], ns: NS, N: number): { x: Float64Array; F: number } {
  const cols = columns(inputNames, ns);
  const F = cols.length;
  const x = new Float64Array(N * F);
  cols.forEach((c, j) => {
    for (let r = 0; r < N; r++) {
      const v = cellOf(c, r);
      x[r * F + j] = v === null ? NaN : Number(v);
    }
  });
  return { x, F };
}

const isMissing = (v: Cell | null): boolean => v === null || (typeof v === 'number' && Number.isNaN(v));

function numericDtype(name: string): TensorData['dtype'] {
  const d = name.toUpperCase();
  return (['FLOAT32', 'FLOAT64', 'INT32', 'INT64', 'BOOL'] as const).find(x => x === d) ?? 'FLOAT64';
}

function shapeOf(N: number, cols: number, like?: TensorData): number[] {
  if (like && tensorCols(like) === cols) return [N, ...like.shape.slice(1)];
  return cols === 1 ? [N] : [N, cols];
}

function put(node: Node, i: number, ns: NS, td: TensorData): void {
  const out = (node.outputs ?? [])[i];
  if (out) ns.set(out.name, td);
}

const putNum = (node: Node, i: number, ns: NS, N: number, data: Float64Array, cols: number,
                dtype: TensorData['dtype'] = 'FLOAT64', like?: TensorData) =>
  put(node, i, ns, { dtype, shape: shapeOf(N, cols, like), data });

/** Publish an [N, F] result to the node's one output: the inputs' logical
 * columns side by side (a single input keeps its shape). */
function putColumns(node: Node, inputNames: string[], ns: NS, N: number, y: Float64Array, F: number,
                     dtype: TensorData['dtype'] = 'FLOAT64') {
  putNum(node, 0, ns, N, y, F, dtype, inputNames.length === 1 ? ns.get(inputNames[0]!) : undefined);
}

// ── omle.core ─────────────────────────────────────────────────────────────────

const identity: OpFn = (node, inputNames, ns) => {
  inputNames.forEach((name, i) => { const td = ns.get(name); if (td) put(node, i, ns, td); });
};

const cast: OpFn = (node, inputNames, ns) => {
  // Numeric only: FLOAT32 rounds to the nearest float32, FLOAT64 is exact, an
  // integer type truncates toward zero (numpy astype, Spark CAST); NaN stays.
  // One output per input, in order (omle.core 0.4): output k is input k cast.
  const n = node.outputs?.length ?? 0;
  if (n !== inputNames.length)
    throw new Error(`omle.core/Cast: one output per input; the node has ${inputNames.length} inputs and ${n} outputs`);
  const to = need(attr(node, 'output_dtype')?.s, node, 'output_dtype').toUpperCase();
  let f: (v: number) => number;
  if (to === 'FLOAT32') f = Math.fround;
  else if (to === 'FLOAT64') f = v => v;
  else if (to === 'INT32' || to === 'INT64') f = Math.trunc;
  else throw new Error(`omle.core/Cast: output_dtype '${to}' is not FLOAT32, FLOAT64, INT32 or INT64`);
  inputNames.forEach((name, k) => {
    const td = need(ns.get(name), node, 'x');
    if (td.dtype === 'STRING' || td.dtype === 'BOOL')
      throw new Error(`omle.core/Cast: a ${td.dtype} input is not cast`);
    const src = td.data as ArrayLike<number>;
    put(node, k, ns, { dtype: numericDtype(to), shape: td.shape, data: Float64Array.from(src, v => f(Number(v))) });
  });
};

const split: OpFn = (node, inputNames, ns, N) => {
  const td = need(ns.get(inputNames[0]!), node, 'x');
  const sections = need(attr(node, 'sections')?.ints, node, 'sections');
  const W = tensorCols(td);
  if (sections.reduce((a, b) => a + b, 0) !== W)
    throw new Error(`omle.core/Split: sections sum to ${sections.reduce((a, b) => a + b, 0)}, the input has ${W} columns`);
  let off = 0;
  sections.forEach((w, i) => {
    if (td.dtype === 'STRING') {
      const src = td.data as string[];
      const part: string[] = [];
      for (let r = 0; r < N; r++) for (let c = 0; c < w; c++) part.push(src[r * W + off + c]!);
      put(node, i, ns, { dtype: 'STRING', shape: w === 1 ? [N] : [N, w], data: part });
    } else {
      const src = td.data as Float64Array;
      const part = new Float64Array(N * w);
      for (let r = 0; r < N; r++) for (let c = 0; c < w; c++) part[r * w + c] = src[r * W + off + c]!;
      putNum(node, i, ns, N, part, w, td.dtype);
    }
    off += w;
  });
};

const reshape: OpFn = (node, inputNames, ns, N) => {
  const td = need(ns.get(inputNames[0]!), node, 'x');
  const sh = need(attr(node, 'new_shape')?.ints, node, 'new_shape');
  const trailing = tensorCols(td);
  // new_shape gives the full shape with N first, or the trailing shape alone.
  const rest = sh.length >= 2 ? sh.slice(1) : sh;
  const known = rest.filter(d => d !== -1).reduce((a, b) => a * b, 1);
  const shape = [N, ...rest.map(d => (d === -1 ? trailing / known : d))];
  if (shape.slice(1).reduce((a, b) => a * b, 1) !== trailing)
    throw new Error(`omle.core/Reshape: new_shape ${JSON.stringify(sh)} does not hold ${trailing} values per row`);
  put(node, 0, ns, { dtype: td.dtype, shape: shape.length === 2 && shape[1] === 1 ? [N] : shape, data: td.data });
};

const select: OpFn = (node, inputNames, ns, N) => {
  const sel = need(ns.get(inputNames[0]!), node, 'selector');
  const cands = inputNames.slice(1).map(n => need(ns.get(n), node, `candidate ${n}`));
  if (cands.length === 0) throw new Error('omle.core/Select: no candidates');
  const W = tensorCols(cands[0]!);
  const isStr = cands[0]!.dtype === 'STRING';
  const out: Cell[] = new Array(N * W);
  for (let r = 0; r < N; r++) {
    const k = Number((sel.data as ArrayLike<unknown>)[r * tensorCols(sel)]);
    if (!Number.isInteger(k) || k < 0 || k >= cands.length)
      throw new Error(`omle.core/Select: selector ${k} is outside [0, ${cands.length})`);
    const src = cands[k]!.data as ArrayLike<Cell>;
    for (let c = 0; c < W; c++) out[r * W + c] = src[r * W + c]!;
  }
  put(node, 0, ns, isStr
    ? { dtype: 'STRING', shape: cands[0]!.shape, data: out as string[] }
    : { dtype: cands[0]!.dtype, shape: cands[0]!.shape, data: Float64Array.from(out as number[]) });
};

const clip: OpFn = (node, inputNames, ns) => {
  const td = need(ns.get(inputNames[0]!), node, 'x');
  const lo = num(node, 'min', -Infinity), hi = num(node, 'max', Infinity);
  const src = td.data as Float64Array;
  // std::clamp: a NaN stays NaN.
  const data = Float64Array.from(src, v => (v < lo ? lo : v > hi ? hi : v));
  put(node, 0, ns, { dtype: td.dtype, shape: td.shape, data });
};

const selectByPrimarySecondary: OpFn = (node, inputNames, ns, N) => {
  const p = need(ns.get(inputNames[0]!), node, 'primary_scores');
  const s = need(ns.get(inputNames[1]!), node, 'secondary_scores');
  const C = tensorCols(p);
  if (tensorCols(s) !== C) throw new Error('omle.core/SelectByPrimarySecondaryScore: the two inputs differ in shape');
  const pd = p.data as Float64Array, sd = s.data as Float64Array;
  const y = new Float64Array(N);
  for (let r = 0; r < N; r++) {
    let best = 0;
    for (let c = 1; c < C; c++) {
      const a = pd[r * C + c]!, b = pd[r * C + best]!;
      if (a > b || (a === b && sd[r * C + c]! > sd[r * C + best]!)) best = c;
    }
    y[r] = best;
  }
  putNum(node, 0, ns, N, y, 1, 'INT64');
};

function reduce(fn: (v: number[]) => number): OpFn {
  return (node, inputNames, ns, N) => {
    const ins = inputNames.map(n => need(ns.get(n), node, `input ${n}`));
    if (ins.length === 0) return;
    const W = tensorCols(ins[0]!);
    for (const t of ins) if (tensorCols(t) !== W) throw new Error(`${node.domain ?? ''}/${node.op}: inputs differ in shape`);
    const y = new Float64Array(N * W);
    const v = new Array<number>(ins.length);
    for (let i = 0; i < N * W; i++) {
      for (let k = 0; k < ins.length; k++) v[k] = Number((ins[k]!.data as ArrayLike<unknown>)[i]);
      y[i] = fn(v);
    }
    put(node, 0, ns, { dtype: 'FLOAT64', shape: ins[0]!.shape, data: y });
  };
}

// As std::min_element / max_element: the first of the extreme values.
const minOf = (v: number[]) => v.reduce((b, x) => (x < b ? x : b));
const maxOf = (v: number[]) => v.reduce((b, x) => (x > b ? x : b));
// The middle value; for an even count the mean of the two middle ones.
const medianOf = (v: number[]) => {
  const s = [...v].sort((a, b) => a - b), h = s.length >> 1;
  return s.length % 2 ? s[h]! : (s[h - 1]! + s[h]!) / 2;
};

const weightedAverage: OpFn = (node, inputNames, ns, N, resolved) => {
  const w = nums(node, 'weights', resolved) ?? [];
  while (w.length < inputNames.length) w.push(1);
  let total = w.slice(0, inputNames.length).reduce((a, b) => a + b, 0);
  if (total === 0) total = 1;
  reduce(v => v.reduce((s, x, k) => s + w[k]! * x, 0) / total)(node, inputNames, ns, N, resolved);
};

const weightedMajorityVote: OpFn = (node, inputNames, ns, N, resolved) => {
  const w = nums(node, 'weights', resolved) ?? [];
  while (w.length < inputNames.length) w.push(1);
  const ins = inputNames.map(n => need(ns.get(n), node, `input ${n}`));
  const isStr = ins[0]?.dtype === 'STRING';
  const out: Cell[] = new Array(N);
  for (let r = 0; r < N; r++) {
    const votes = new Map<Cell, number>();
    ins.forEach((t, k) => {
      const v = (t.data as ArrayLike<Cell>)[r * tensorCols(t)]!;
      votes.set(v, (votes.get(v) ?? 0) + w[k]!);
    });
    // The heaviest label; a tie goes to the smallest, as MajorityVote here.
    let best: Cell | undefined, bw = -Infinity;
    for (const [label, s] of votes)
      if (s > bw || (s === bw && best !== undefined && label < best)) { best = label; bw = s; }
    out[r] = best!;
  }
  put(node, 0, ns, isStr
    ? { dtype: 'STRING', shape: [N], data: out as string[] }
    : { dtype: ins[0]?.dtype ?? 'FLOAT64', shape: [N], data: Float64Array.from(out as number[]) });
};

// ── omle.feature: lookups and encoders ───────────────────────────────────────

const discretizer: OpFn = (node, inputNames, ns, N, resolved) => {
  const left = need(nums(node, 'bin_left', resolved), node, 'bin_left');
  const right = need(nums(node, 'bin_right', resolved), node, 'bin_right');
  const lc = nums(node, 'left_closed', resolved) ?? left.map(() => 1);
  const rc = nums(node, 'right_closed', resolved) ?? left.map(() => 1);
  const vals = need(nums(node, 'bin_values', resolved), node, 'bin_values');
  const cols = columns(inputNames, ns);
  const F = cols.length;
  const offsets = nums(node, 'bin_offsets', resolved) ?? [0, ...cols.map(() => left.length)];
  // Without per-column offsets every interval applies to every column.
  const per = offsets.length === F + 1
    ? (j: number) => [offsets[j]!, offsets[j + 1]!]
    : () => [0, left.length];
  const def = scalar(node, 'default_value'), miss = scalar(node, 'map_missing_to');
  const y = new Float64Array(N * F);
  cols.forEach((c, j) => {
    const [a, b] = per(j);
    for (let r = 0; r < N; r++) {
      const x = cellOf(c, r);
      let v = NaN;
      if (isMissing(x)) v = miss === undefined ? NaN : Number(miss);
      else {
        v = def === undefined ? NaN : Number(def);
        const xv = Number(x);
        for (let k = a!; k < b!; k++) {
          const inL = lc[k] ? xv >= left[k]! : xv > left[k]!;
          const inR = rc[k] ? xv <= right[k]! : xv < right[k]!;
          if (inL && inR) { v = vals[k]!; break; }
        }
      }
      y[r * F + j] = v;
    }
  });
  putColumns(node, inputNames, ns, N, y, F, numericDtype(str(node, 'output_dtype', 'FLOAT64')));
};

const normDiscrete: OpFn = (node, inputNames, ns, N) => {
  const target = need(scalar(node, 'value'), node, 'value');
  const miss = scalar(node, 'map_missing_to');
  const c = columns(inputNames, ns);
  const F = c.length;
  const y = new Float64Array(N * F);
  c.forEach((col, j) => {
    for (let r = 0; r < N; r++) {
      const x = cellOf(col, r);
      y[r * F + j] = isMissing(x) ? (miss === undefined ? NaN : Number(miss))
        : (typeof target === 'string' ? x === target : Number(x) === Number(target)) ? 1 : 0;
    }
  });
  putNum(node, 0, ns, N, y, F, numericDtype(str(node, 'output_dtype', 'INT64')), ns.get(inputNames[0]!));
};

const mapValues: OpFn = (node, inputNames, ns, N, resolved) => {
  const keys = need(list(node, 'keys', resolved), node, 'keys');
  const values = need(list(node, 'values', resolved), node, 'values');
  const def = scalar(node, 'default_value'), miss = scalar(node, 'map_missing_to');
  // A null key never matches: a missing input takes map_missing_to instead.
  // A null value is a missing result.
  const index = new Map<Cell, Cell | null>();
  keys.forEach((k, i) => {
    const v = values[i];
    if (k !== null && v !== undefined && !index.has(k)) index.set(k, v);
  });
  const c = columns(inputNames, ns);
  const F = c.length;
  const out: (Cell | null)[] = new Array(N * F);
  const stringValues = values.some(v => typeof v === 'string');
  c.forEach((col, j) => {
    for (let r = 0; r < N; r++) {
      const x = cellOf(col, r);
      let v: Cell | null | undefined;
      if (x === null || isMissing(x)) v = miss;
      else v = index.has(x) ? index.get(x) : def;
      // No match and no default_value, or a missing input and no
      // map_missing_to: a missing result, null or NaN (strings gave "").
      out[r * F + j] = v ?? (stringValues ? null : NaN);
    }
  });
  const like = ns.get(inputNames[0]!);
  if (stringValues) {
    put(node, 0, ns, { dtype: 'STRING', shape: shapeOf(N, F, like),
                       data: out.map(v => (v === null ? null : String(v))) });
  }
  else putNum(node, 0, ns, N, Float64Array.from(out, Number), F,
              numericDtype(str(node, 'output_dtype', 'FLOAT64')), like);
};

const labelBinarizer: OpFn = (node, inputNames, ns, N, resolved) => {
  const classes = need(list(node, 'classes', resolved), node, 'classes');
  const neg = num(node, 'neg_label', 0), pos = num(node, 'pos_label', 1);
  const K = classes.length;
  const col = columns(inputNames, ns)[0]!;
  const same = (x: Cell | null, k: number) => x !== null &&
    (typeof classes[k] === 'string' ? String(x) === classes[k] : Number(x) === classes[k]);
  const dtype = numericDtype(str(node, 'output_dtype', 'INT64'));
  if (K === 2) {
    const y = new Float64Array(N);
    for (let r = 0; r < N; r++) y[r] = same(cellOf(col, r), 1) ? pos : neg;
    putNum(node, 0, ns, N, y, 1, dtype);
    return;
  }
  const y = new Float64Array(N * K).fill(neg);
  for (let r = 0; r < N; r++) {
    const x = cellOf(col, r);
    for (let k = 0; k < K; k++) if (same(x, k)) { y[r * K + k] = pos; break; }
  }
  putNum(node, 0, ns, N, y, K, dtype);
};

const multiLabelBinarizer: OpFn = (node, inputNames, ns, N, resolved) => {
  const classes = need(list(node, 'classes', resolved), node, 'classes');
  const K = classes.length;
  const index = new Map<string, number>();
  classes.forEach((c, k) => index.set(String(c), k));
  const cols = columns(inputNames, ns);
  const y = new Float64Array(N * K);
  for (let r = 0; r < N; r++)
    for (const c of cols) {
      const x = cellOf(c, r);
      if (x === null || x === '' || (typeof x === 'number' && Number.isNaN(x))) continue;
      const k = index.get(String(x));
      if (k !== undefined) y[r * K + k] = 1;
    }
  putNum(node, 0, ns, N, y, K, numericDtype(str(node, 'output_dtype', 'INT64')));
};

const missingIndicator: OpFn = (node, inputNames, ns, N, resolved) => {
  const cols = columns(inputNames, ns);
  const mode = str(node, 'features_mode', 'missing_only');
  const listed = nums(node, 'feature_indices', resolved);
  const idx = mode === 'all' || !listed ? cols.map((_, j) => j) : listed;
  if (mode !== 'all' && listed && bool(node, 'error_on_new', true)) {
    const known = new Set(listed);
    cols.forEach((c, j) => {
      if (known.has(j)) return;
      for (let r = 0; r < N; r++)
        if (isMissing(cellOf(c, r)))
          throw new Error(`omle.feature/MissingIndicator: column ${j} has missing values it had none of when fitted (error_on_new)`);
    });
  }
  const W = idx.length;
  const y = new Float64Array(N * W);
  for (let r = 0; r < N; r++)
    idx.forEach((j, k) => { y[r * W + k] = isMissing(cellOf(cols[j]!, r)) ? 1 : 0; });
  putNum(node, 0, ns, N, y, W, numericDtype(str(node, 'output_dtype', 'INT64')));
};

// Java's Double.toString, which Spark's FeatureHasher keys a categorical
// number with: "3.0", "0.001", "1.0E-4", "1.0E7"; shortest round-trip digits.
export function javaDoubleString(x: number): string {
  if (Number.isNaN(x)) return 'NaN';
  if (!Number.isFinite(x)) return x > 0 ? 'Infinity' : '-Infinity';
  if (x === 0) return Object.is(x, -0) ? '-0.0' : '0.0';
  const ax = Math.abs(x);
  if (ax >= 1e-3 && ax < 1e7) {
    const s = String(x);
    return s.includes('.') ? s : s + '.0';
  }
  const [mant, exp] = x.toExponential().split('e');
  return (mant!.includes('.') ? mant! : mant + '.0') + 'E' + Number(exp);
}

const featureHasher: OpFn = (node, inputNames, ns, N) => {
  const K = num(node, 'num_features', 1 << 18);
  if (!(K >= 1)) throw new Error('omle.feature/FeatureHasher: num_features must be >= 1');
  const names = need(attr(node, 'column_names')?.strings, node, 'column_names');
  if (names.length !== inputNames.length)
    throw new Error('omle.feature/FeatureHasher: column_names must name every input');
  const categorical = attr(node, 'categorical')?.ints ?? [];
  const bucket = (key: string) => ((murmur3Hash(key, 42) % K) + K) % K;
  const y = new Float64Array(N * K);
  inputNames.forEach((name, c) => {
    const td = need(ns.get(name), node, `input ${name}`);
    const W = tensorCols(td);
    const data = td.data as ArrayLike<unknown>;
    const isBool = td.dtype === 'BOOL' || typeof data[0] === 'boolean';
    const isInt = /^U?INT/.test(td.dtype);
    const nameBucket = bucket(names[c]!);
    for (let r = 0; r < N; r++) {
      const v = data[r * W];
      if (v === null || v === undefined) continue;
      if (typeof v === 'string') { y[r * K + bucket(`${names[c]}=${v}`)] += 1; continue; }
      const x = Number(v);
      if (Number.isNaN(x)) continue;
      if (isBool) y[r * K + bucket(`${names[c]}=${x !== 0 ? 'true' : 'false'}`)] += 1;
      else if (categorical[c]) y[r * K + bucket(`${names[c]}=${isInt ? String(Math.trunc(x)) : javaDoubleString(x)}`)] += 1;
      else y[r * K + nameBucket] += x;
    }
  });
  putNum(node, 0, ns, N, y, K);
};

// ── omle.feature: decompositions ─────────────────────────────────────────────

/** Y = (X - mean) M^T, M: [k, F]. */
function project(x: Float64Array, N: number, F: number, M: Float64Array, k: number, mean?: number[] | null): Float64Array {
  if (M.length !== k * F) throw new Error(`components hold ${M.length} values, expected ${k} x ${F}`);
  const y = new Float64Array(N * k);
  for (let r = 0; r < N; r++)
    for (let c = 0; c < k; c++) {
      let s = 0;
      for (let f = 0; f < F; f++) s += (x[r * F + f]! - (mean ? mean[f] ?? 0 : 0)) * M[c * F + f]!;
      y[r * k + c] = s;
    }
  return y;
}

const sparsePCA: OpFn = (node, inputNames, ns, N, resolved) => {
  const { x, F } = dense(inputNames, ns, N);
  const C = need(matrix(node, 'components', resolved), node, 'components');
  putNum(node, 0, ns, N, project(x, N, F, C.m, C.rows, nums(node, 'mean', resolved)), C.rows);
};

const fastICA: OpFn = (node, inputNames, ns, N, resolved) => {
  const { x, F } = dense(inputNames, ns, N);
  const C = need(matrix(node, 'components', resolved), node, 'components');
  const mean = nums(node, 'mean', resolved);
  const Wh = matrix(node, 'whitening', resolved);
  // (X - mean) W^T, then the ICA projection; without whitening, centring and
  // projection in one step.
  if (Wh) {
    const mid = project(x, N, F, Wh.m, Wh.rows, mean);
    putNum(node, 0, ns, N, project(mid, N, Wh.rows, C.m, C.rows), C.rows);
  } else {
    putNum(node, 0, ns, N, project(x, N, F, C.m, C.rows, mean), C.rows);
  }
};

/** Gauss-Jordan inverse with partial pivoting, or null when singular. */
function invert(m: Float64Array, k: number): Float64Array | null {
  const a = Float64Array.from(m), inv = new Float64Array(k * k);
  for (let i = 0; i < k; i++) inv[i * k + i] = 1;
  for (let c = 0; c < k; c++) {
    let piv = c;
    for (let r = c + 1; r < k; r++) if (Math.abs(a[r * k + c]!) > Math.abs(a[piv * k + c]!)) piv = r;
    if (Math.abs(a[piv * k + c]!) < 1e-300) return null;
    if (piv !== c)
      for (let j = 0; j < k; j++) {
        [a[c * k + j], a[piv * k + j]] = [a[piv * k + j]!, a[c * k + j]!];
        [inv[c * k + j], inv[piv * k + j]] = [inv[piv * k + j]!, inv[c * k + j]!];
      }
    const d = a[c * k + c]!;
    for (let j = 0; j < k; j++) { a[c * k + j]! /= d; inv[c * k + j]! /= d; }
    for (let r = 0; r < k; r++) {
      if (r === c) continue;
      const f = a[r * k + c]!;
      if (f === 0) continue;
      for (let j = 0; j < k; j++) { a[r * k + j]! -= f * a[c * k + j]!; inv[r * k + j]! -= f * inv[c * k + j]!; }
    }
  }
  return inv;
}

const factorAnalysis: OpFn = (node, inputNames, ns, N, resolved) => {
  const { x, F } = dense(inputNames, ns, N);
  const C = need(matrix(node, 'components', resolved), node, 'components');
  const mean = need(nums(node, 'mean', resolved), node, 'mean');
  const noise = nums(node, 'noise_variance', resolved);
  const k = C.rows;
  let M = C.m;
  // scikit-learn's transform, the posterior mean of the factors:
  // Wpsi = W / psi, cov_z = inv(I + Wpsi W^T), Z = (X - mean) Wpsi^T cov_z.
  if (noise && noise.length > 0) {
    const wpsi = new Float64Array(k * F);
    for (let i = 0; i < k; i++)
      for (let f = 0; f < F; f++) wpsi[i * F + f] = noise[f] !== 0 ? C.m[i * F + f]! / noise[f]! : 0;
    const m = new Float64Array(k * k);
    for (let i = 0; i < k; i++)
      for (let j = 0; j < k; j++) {
        let s = i === j ? 1 : 0;
        for (let f = 0; f < F; f++) s += wpsi[i * F + f]! * C.m[j * F + f]!;
        m[i * k + j] = s;
      }
    const inv = invert(m, k);
    if (inv) {
      M = new Float64Array(k * F);
      for (let i = 0; i < k; i++)
        for (let f = 0; f < F; f++) {
          let s = 0;
          for (let j = 0; j < k; j++) s += inv[i * k + j]! * wpsi[j * F + f]!;
          M[i * F + f] = s;
        }
    }
  }
  putNum(node, 0, ns, N, project(x, N, F, M, k, mean), k);
};

const kernelPCA: OpFn = (node, inputNames, ns, N, resolved) => {
  const { x, F } = dense(inputNames, ns, N);
  const A = need(matrix(node, 'dual_components', resolved), node, 'dual_components');
  const kernel = need(attr(node, 'kernel')?.s, node, 'kernel');
  const M = A.cols;  // training samples
  const K = new Float64Array(N * M);
  if (kernel === 'precomputed') {
    if (F !== M) throw new Error(`omle.feature/KernelPCA: precomputed kernel rows have ${F} values, expected ${M}`);
    K.set(x);
  } else {
    const T = need(matrix(node, 'fit_samples', resolved), node, 'fit_samples');
    if (T.cols !== F || T.rows !== M)
      throw new Error(`omle.feature/KernelPCA: fit_samples is ${T.rows} x ${T.cols}, expected ${M} x ${F}`);
    const gamma = num(node, 'gamma', 1 / F), degree = num(node, 'degree', 3), coef0 = num(node, 'coef0', 1);
    const dot = (i: number, j: number) => { let s = 0; for (let f = 0; f < F; f++) s += x[i * F + f]! * T.m[j * F + f]!; return s; };
    const norm = (a: ArrayLike<number>, o: number) => { let s = 0; for (let f = 0; f < F; f++) s += a[o + f]! ** 2; return Math.sqrt(s); };
    let k: (i: number, j: number) => number;
    switch (kernel) {
      case 'linear': k = dot; break;
      case 'poly': case 'polynomial': k = (i, j) => (gamma * dot(i, j) + coef0) ** degree; break;
      case 'sigmoid': k = (i, j) => Math.tanh(gamma * dot(i, j) + coef0); break;
      case 'rbf': k = (i, j) => {
        let s = 0;
        for (let f = 0; f < F; f++) { const d = x[i * F + f]! - T.m[j * F + f]!; s += d * d; }
        return Math.exp(-gamma * s);
      }; break;
      case 'cosine': k = (i, j) => {
        const d = norm(x, i * F) * norm(T.m, j * F);
        return d === 0 ? 0 : dot(i, j) / d;
      }; break;
      default: throw new Error(`omle.feature/KernelPCA: kernel '${kernel}' is not implemented`);
    }
    for (let i = 0; i < N; i++) for (let j = 0; j < M; j++) K[i * M + j] = k(i, j);
  }
  // Centring as in the fit: K - mean of the row - fitted column mean + fitted overall mean.
  const colMean = nums(node, 'kernel_center_row_mean', resolved);
  if (colMean) {
    const all = nums(node, 'kernel_center_all_mean', resolved)?.[0] ?? 0;
    for (let i = 0; i < N; i++) {
      let rm = 0;
      for (let j = 0; j < M; j++) rm += K[i * M + j]!;
      rm /= M;
      for (let j = 0; j < M; j++) K[i * M + j]! += -rm - (colMean[j] ?? 0) + all;
    }
  }
  const y = new Float64Array(N * A.rows);
  for (let i = 0; i < N; i++)
    for (let c = 0; c < A.rows; c++) {
      let s = 0;
      for (let j = 0; j < M; j++) s += K[i * M + j]! * A.m[c * M + j]!;
      y[i * A.rows + c] = s;
    }
  putNum(node, 0, ns, N, y, A.rows);
};

// Solves A_PP z_P = b_P for the coordinates in P (z is 0 elsewhere) by
// Cholesky; false when A_PP is not positive definite.
function solvePassive(A: Float64Array, b: Float64Array, P: Uint8Array, k: number, z: Float64Array): boolean {
  const idx: number[] = [];
  for (let t = 0; t < k; t++) if (P[t]) idx.push(t);
  const p = idx.length, L = new Float64Array(p * p);
  for (let i = 0; i < p; i++)
    for (let j = 0; j <= i; j++) {
      let s = A[idx[i]! * k + idx[j]!]!;
      for (let c = 0; c < j; c++) s -= L[i * p + c]! * L[j * p + c]!;
      if (i === j) {
        if (!(s > 0)) return false;
        L[i * p + i] = Math.sqrt(s);
      } else L[i * p + j] = s / L[j * p + j]!;
    }
  const y = new Float64Array(p);
  for (let i = 0; i < p; i++) {
    let s = b[idx[i]!]!;
    for (let c = 0; c < i; c++) s -= L[i * p + c]! * y[c]!;
    y[i] = s / L[i * p + i]!;
  }
  z.fill(0);
  for (let i = p - 1; i >= 0; i--) {
    let s = y[i]!;
    for (let c = i + 1; c < p; c++) s -= L[c * p + i]! * z[idx[c]!]!;
    z[idx[i]!] = s / L[i * p + i]!;
  }
  return true;
}

// The minimizer over w >= 0 of 0.5 w'Aw - b'w by the Lawson-Hanson
// active-set method on the normal equations (omle-runtime's nnls_normal):
// exact however badly A is conditioned. False when a subproblem is not
// positive definite.
function nnlsNormal(A: Float64Array, b: Float64Array, k: number, w: Float64Array): boolean {
  const P = new Uint8Array(k), z = new Float64Array(k);
  w.fill(0);
  const tol = 16 * k * Number.EPSILON;
  for (let outer = 0; outer < 3 * k + 3; outer++) {
    let best = -1, bestG = 0;
    for (let t = 0; t < k; t++) {
      let s = b[t]!, scale = Math.abs(b[t]!);
      for (let u = 0; u < k; u++) {
        s -= A[t * k + u]! * w[u]!;
        scale += Math.abs(A[t * k + u]! * w[u]!);
      }
      if (!P[t] && s > tol * scale && s > bestG) { best = t; bestG = s; }
    }
    if (best < 0) return true;
    P[best] = 1;
    for (let inner = 0; inner <= k; inner++) {
      if (!solvePassive(A, b, P, k, z)) return false;
      let feasible = true;
      for (let t = 0; t < k; t++) if (P[t] && !(z[t]! > 0)) feasible = false;
      if (feasible) { w.set(z); break; }
      if (inner === 0 && z[best]! <= 0) { P[best] = 0; return true; }
      // Step toward z until the first passive coordinate reaches 0; it, and
      // any other the step takes to 0, leave the passive set.
      let alpha = 1, hit = -1;
      for (let t = 0; t < k; t++)
        if (P[t] && z[t]! <= 0) {
          const a = w[t]! / (w[t]! - z[t]!);
          if (hit < 0 || a < alpha) { alpha = a; hit = t; }
        }
      for (let t = 0; t < k; t++) {
        if (!P[t]) continue;
        w[t] = w[t]! + alpha * (z[t]! - w[t]!);
        if (t === hit || w[t]! <= 0) { w[t] = 0; P[t] = 0; }
      }
    }
  }
  return true;
}

const nmf: OpFn = (node, inputNames, ns, N, resolved) => {
  const { x, F } = dense(inputNames, ns, N);
  const H = need(matrix(node, 'components', resolved), node, 'components');
  if (H.cols !== F) throw new Error(`omle.feature/NMF: input has ${F} features, components ${H.cols}`);
  const k = H.rows, l1 = num(node, 'l1_reg', 0), l2 = num(node, 'l2_reg', 0);
  const A = new Float64Array(k * k);
  for (let t = 0; t < k; t++)
    for (let u = 0; u < k; u++) {
      let s = 0;
      for (let f = 0; f < F; f++) s += H.m[t * F + f]! * H.m[u * F + f]!;
      A[t * k + u] = s + (t === u ? l2 : 0);
    }
  const y = new Float64Array(N * k), b = new Float64Array(k), w = new Float64Array(k);
  for (let r = 0; r < N; r++) {
    for (let t = 0; t < k; t++) {
      let s = 0;
      for (let f = 0; f < F; f++) s += H.m[t * F + f]! * x[r * F + f]!;
      b[t] = s - l1;
    }
    // Exactly, by an active-set solve. Coordinate descent, the fallback when
    // A is only positive semidefinite, converges at about 1 - 1/cond(A) per
    // sweep: its cap stopped it far from the minimum on badly scaled columns.
    if (nnlsNormal(A, b, k, w)) { y.set(w, r * k); continue; }
    w.fill(0);
    for (let sweep = 0; sweep < 100000; sweep++) {
      let moved = false;
      for (let t = 0; t < k; t++) {
        if (A[t * k + t] === 0) continue;
        let g = -b[t]!;
        for (let u = 0; u < k; u++) g += A[t * k + u]! * w[u]!;
        const next = Math.max(0, w[t]! - g / A[t * k + t]!);
        if (next !== w[t]) { moved = true; w[t] = next; }
      }
      if (!moved) break;
    }
    y.set(w, r * k);
  }
  putNum(node, 0, ns, N, y, k);
};

// The digamma functions of LatentDirichletAllocation's digamma attribute.
const EULER_GAMMA = 0.5772156649015329;
function digammaExact(x: number): number {
  let r = 0;
  while (x < 6) { r -= 1 / x; x += 1; }
  const f = 1 / (x * x);
  return r + Math.log(x) - 0.5 / x -
    f * (1 / 12 - f * (1 / 120 - f * (1 / 252 - f * (1 / 240 - f * (1 / 132)))));
}
function digammaSklearn(x: number): number {
  if (x <= 1e-6) return -EULER_GAMMA - 1 / x;
  let r = 0;
  while (x < 6) { r -= 1 / x; x += 1; }
  let q = 1 / x;
  r += Math.log(x) - 0.5 * q;
  q = q * q;
  return r - q * ((1 / 12) - q * ((1 / 120) - q * (1 / 252)));
}
function digammaCommons(x: number): number {
  if (!Number.isFinite(x)) return x;
  if (x > 0 && x <= 1e-5) return -EULER_GAMMA - 1 / x;
  // psi(x) = psi(x + 1) - 1/x down to x >= 49, the subtractions innermost first.
  let n = 0;
  while (x + n < 49) n++;
  const z = x + n, inv = 1 / (z * z);
  let r = Math.log(z) - 0.5 / z - inv * ((1 / 12) + inv * (1 / 120 - inv / 252));
  for (let i = n - 1; i >= 0; i--) r = r - 1 / (x + i);
  return r;
}

const lda: OpFn = (node, inputNames, ns, N, resolved) => {
  const { x, F } = dense(inputNames, ns, N);
  const C = need(matrix(node, 'components', resolved), node, 'components');
  if (C.cols !== F) throw new Error(`omle.feature/LatentDirichletAllocation: input has ${F} features, components ${C.cols}`);
  const k = C.rows;
  const perTopic = (name: string, def: number): number[] => {
    const v = nums(node, name, resolved);
    if (!v) return new Array<number>(k).fill(def);
    if (v.length === 1) return new Array<number>(k).fill(v[0]!);
    if (v.length !== k) throw new Error(`omle.feature/LatentDirichletAllocation: ${name} has ${v.length} values, expected ${k}`);
    return v;
  };
  const alpha = perTopic('doc_topic_prior', 1 / k), gamma0 = perTopic('initial_doc_topic', 1);
  const maxIterAttr = num(node, 'max_doc_update_iter', 100);
  const maxIter = maxIterAttr > 0 ? maxIterAttr : 1000000;
  const tol = num(node, 'mean_change_tol', 1e-3);
  const eps = num(node, 'phi_norm_epsilon', Number.EPSILON);
  const emptyZeros = str(node, 'empty_document', 'prior') === 'zeros';
  const psiName = str(node, 'digamma', 'exact');
  const psi = psiName === 'scikit-learn' ? digammaSklearn : psiName === 'commons-math' ? digammaCommons
    : psiName === 'exact' ? digammaExact : null;
  if (!psi) throw new Error(`omle.feature/LatentDirichletAllocation: unknown digamma '${psiName}'`);

  const eb = new Float64Array(k * F);
  for (let t = 0; t < k; t++) {
    let s = 0;
    for (let w = 0; w < F; w++) s += C.m[t * F + w]!;
    const ps = psi(s);
    for (let w = 0; w < F; w++) eb[t * F + w] = Math.exp(psi(C.m[t * F + w]!) - ps);
  }
  const et0 = new Float64Array(k);
  {
    const ps = psi(gamma0.reduce((a, b) => a + b, 0));
    for (let t = 0; t < k; t++) et0[t] = Math.exp(psi(gamma0[t]!) - ps);
  }
  const y = new Float64Array(N * k);
  for (let r = 0; r < N; r++) {
    const ids: number[] = [], cnts: number[] = [];
    for (let w = 0; w < F; w++) { const v = x[r * F + w]!; if (v !== 0) { ids.push(w); cnts.push(v); } }
    if (ids.length === 0 && emptyZeros) continue;
    const gamma = Float64Array.from(gamma0), et = Float64Array.from(et0);
    const phi = new Float64Array(ids.length), last = new Float64Array(k);
    for (let it = 0; it < maxIter; it++) {
      last.set(gamma);
      for (let j = 0; j < ids.length; j++) {
        let s = eps;
        for (let t = 0; t < k; t++) s += et[t]! * eb[t * F + ids[j]!]!;
        phi[j] = cnts[j]! / s;
      }
      let gsum = 0;
      for (let t = 0; t < k; t++) {
        let s = 0;
        for (let j = 0; j < ids.length; j++) s += phi[j]! * eb[t * F + ids[j]!]!;
        gamma[t] = et[t]! * s + alpha[t]!;
        gsum += gamma[t]!;
      }
      const ps = psi(gsum);
      let change = 0;
      for (let t = 0; t < k; t++) { et[t] = Math.exp(psi(gamma[t]!) - ps); change += Math.abs(gamma[t]! - last[t]!); }
      if (change / k < tol) break;
    }
    const total = gamma.reduce((a, b) => a + b, 0);
    for (let t = 0; t < k; t++) y[r * k + t] = gamma[t]! / total;
  }
  putNum(node, 0, ns, N, y, k);
};

const knnImputer: OpFn = (node, inputNames, ns, N, resolved) => {
  const { x, F } = dense(inputNames, ns, N);
  const T = need(matrix(node, 'train_features', resolved), node, 'train_features');
  if (T.cols !== F) throw new Error(`omle.feature/KNNImputer: input has ${F} features, train_features ${T.cols}`);
  const M = T.rows, tx = T.m;
  const kNeighbors = num(node, 'n_neighbors', 5);
  const useDistance = str(node, 'weights', 'uniform') === 'distance';
  const metric = str(node, 'metric', 'nan_euclidean');
  if (metric !== 'nan_euclidean') throw new Error(`omle.feature/KNNImputer: metric '${metric}' is not implemented`);
  const formula = str(node, 'distance_formula', 'direct');
  const keepEmpty = bool(node, 'keep_empty_features', false);
  if (formula !== 'direct' && formula !== 'expanded')
    throw new Error(`omle.feature/KNNImputer: unknown distance_formula '${formula}'`);
  const colMean = new Float64Array(F).fill(NaN);
  for (let f = 0; f < F; f++) {
    let s = 0, n = 0;
    for (let i = 0; i < M; i++) { const v = tx[i * F + f]!; if (!Number.isNaN(v)) { s += v; n++; } }
    if (n > 0) colMean[f] = s / n;
  }
  // A FLOAT32 node (its constants float32) reads float32 inputs; it then
  // rounds where the spec's float32 rule says, scikit-learn's float32 steps.
  const f32 = inputNames.every(n => ns.get(n)?.dtype === 'FLOAT32');
  const r32 = f32 ? Math.fround : (v: number) => v;
  const y = Float64Array.from(x);
  const dist = new Float64Array(M);
  for (let s = 0; s < N; s++) {
    const missing: number[] = [];
    for (let f = 0; f < F; f++) if (Number.isNaN(x[s * F + f]!)) missing.push(f);
    if (missing.length === 0) continue;
    for (let i = 0; i < M; i++) {
      let cnt = 0;
      if (formula === 'direct') {
        let sq = 0;
        for (let f = 0; f < F; f++) {
          const q = x[s * F + f]!, t = tx[i * F + f]!;
          if (Number.isNaN(q) || Number.isNaN(t)) continue;
          if (f32) { const d = Math.fround(q - t); sq = Math.fround(sq + Math.fround(d * d)); }
          else sq += (q - t) ** 2;
          cnt++;
        }
        dist[i] = cnt === 0 ? NaN
          : f32 ? Math.fround(Math.sqrt(Math.fround(Math.fround(sq * F) / cnt)))
            : Math.sqrt(sq * F / cnt);
        continue;
      }
      // scikit-learn's nan_euclidean_distances, in its order.
      let dot = 0, xx = 0, yy = 0, xMy = 0, yMx = 0;
      for (let f = 0; f < F; f++) {
        const q = x[s * F + f]!, t = tx[i * F + f]!;
        const qm = Number.isNaN(q), tm = Number.isNaN(t);
        const q0 = qm ? 0 : q, t0 = tm ? 0 : t;
        dot += q0 * t0; xx += q0 * q0; yy += t0 * t0;
        if (tm) xMy = r32(xMy + r32(q0 * q0));
        if (qm) yMx = r32(yMx + r32(t0 * t0));
        if (!qm && !tm) cnt++;
      }
      // In float32 the first max is computed in float64 and rounded, then
      // the rest is float32 (scikit-learn's _euclidean_distances_upcast).
      let sq = r32(Math.max(0, (-2 * dot + xx) + yy));
      sq = r32(sq - xMy); sq = r32(sq - yMx); sq = Math.max(0, sq);
      dist[i] = cnt === 0 ? NaN
        : f32 ? Math.fround(Math.sqrt(Math.fround(Math.fround(sq / cnt) * F)))
          : Math.sqrt(sq / cnt * F);
    }
    for (const f of missing) {
      const donors: number[] = [];
      for (let i = 0; i < M; i++) if (!Number.isNaN(tx[i * F + f]!)) donors.push(i);
      // No training value in this column: 0 with keep_empty_features
      // (scikit-learn's fill), else null (scikit-learn drops the column).
      if (donors.length === 0) { if (keepEmpty) y[s * F + f] = 0; continue; }
      const n = Math.min(kNeighbors, donors.length);
      // Nearest first, NaN distances last, ties by row.
      donors.sort((a, b) => {
        const da = dist[a]!, db = dist[b]!;
        const an = Number.isNaN(da), bn = Number.isNaN(db);
        if (an !== bn) return an ? 1 : -1;
        if (!an && da !== db) return da - db;
        return a - b;
      });
      const chosen = donors.slice(0, n);
      if (!chosen.some(i => !Number.isNaN(dist[i]!))) { y[s * F + f] = colMean[f]!; continue; }
      const anyZero = chosen.some(i => dist[i] === 0);
      let numer = 0, den = 0;
      for (const i of chosen) {
        const d = dist[i]!;
        if (Number.isNaN(d)) continue;
        const w = !useDistance ? 1 : anyZero ? (d === 0 ? 1 : 0) : r32(1 / d);
        numer = r32(numer + r32(w * tx[i * F + f]!)); den = r32(den + w);
      }
      y[s * F + f] = r32(numer / den);
    }
  }
  putColumns(node, inputNames, ns, N, y, F);
};

// ── omle.ml ───────────────────────────────────────────────────────────────────

const associationRules: OpFn = (node, inputNames, ns, N) => {
  const ante = need(attr(node, 'antecedents')?.strings, node, 'antecedents');
  const cons = need(attr(node, 'consequents')?.strings, node, 'consequents');
  const aOff = need(attr(node, 'antecedent_offsets')?.ints, node, 'antecedent_offsets');
  const cOff = need(attr(node, 'consequent_offsets')?.ints, node, 'consequent_offsets');
  const ok = (off: number[], total: number) =>
    off.length > 0 && off[0] === 0 && off[off.length - 1] === total && off.every((v, i) => i === 0 || v >= off[i - 1]!);
  if (aOff.length !== cOff.length || !ok(aOff, ante.length) || !ok(cOff, cons.length))
    throw new Error('omle.ml/AssociationRules: the offsets must have R + 1 entries, start at 0, never decrease and end at the item count');
  const R = aOff.length - 1;
  const K = Math.max(1, new Set(cons).size);
  const td = need(ns.get(inputNames[0]!), node, 'x');
  if (td.dtype !== 'STRING') throw new Error('omle.ml/AssociationRules: input must be a string tensor');
  const W = tensorCols(td);
  const src = td.data as string[];
  const out: string[] = new Array<string>(N * K).fill('');
  for (let r = 0; r < N; r++) {
    const items = new Set<string>();
    for (let c = 0; c < W; c++) { const s = src[r * W + c]; if (s) items.add(s); }
    if (items.size === 0) continue;
    const emitted = new Set<string>();
    let col = 0;
    for (let k = 0; k < R; k++) {
      let holds = true;
      for (let a = aOff[k]!; a < aOff[k + 1]! && holds; a++) holds = items.has(ante[a]!);
      if (!holds) continue;
      for (let b = cOff[k]!; b < cOff[k + 1]!; b++) {
        const item = cons[b]!;
        if (items.has(item) || emitted.has(item)) continue;
        emitted.add(item);
        out[r * K + col++] = item;
      }
    }
  }
  put(node, 0, ns, { dtype: 'STRING', shape: [N, K], data: out });
};

// ── omle.text ─────────────────────────────────────────────────────────────────

function stringMap(fn: (s: string) => string): OpFn {
  return (node, inputNames, ns) => {
    const td = need(ns.get(inputNames[0]!), node, 'x');
    if (td.dtype !== 'STRING') throw new Error(`omle.text/${node.op}: input must be a string tensor`);
    // A null (missing) string stays null; "" is an ordinary value.
    put(node, 0, ns, { dtype: 'STRING', shape: td.shape,
                       data: (td.data as (string | null)[]).map(s => (s === null || s === undefined ? null : fn(s))) });
  };
}

// ASCII whitespace, as Java's \s and the runtime have it.
const ASCII_WS = ' \t\n\v\f\r';
const trimAscii = (s: string) => {
  let b = 0, e = s.length;
  while (b < e && ASCII_WS.includes(s[b]!)) b++;
  while (e > b && ASCII_WS.includes(s[e - 1]!)) e--;
  return s.slice(b, e);
};

const stringReplace: OpFn = (node, inputNames, ns, N, resolved) => {
  const old = str(node, 'old', ''), rep = str(node, 'new', '');
  const all = bool(node, 'replace_all', true);
  stringMap(s => (old === '' ? s : all ? s.split(old).join(rep) : s.replace(old, () => rep)))(node, inputNames, ns, N, resolved);
};

const regexReplace: OpFn = (node, inputNames, ns, N, resolved) => {
  let pattern = need(attr(node, 'pattern')?.s, node, 'pattern');
  const rep = str(node, 'replacement', '');
  if (pattern.startsWith('(?u)')) pattern = pattern.slice(4);
  let re: RegExp;
  try { re = new RegExp(pattern, 'gu'); } catch { re = new RegExp(pattern, 'g'); }
  stringMap(s => s.replace(re, rep))(node, inputNames, ns, N, resolved);
};

// ── Dispatch ──────────────────────────────────────────────────────────────────

export const OPERATORS: Record<string, OpFn> = {
  Identity: identity,
  Cast: cast,
  Split: split,
  Reshape: reshape,
  Select: select,
  Clip: clip,
  // omle.js holds every tensor dense, so these change nothing it can see.
  SparseToDense: identity,
  DenseToSparse: identity,
  SelectByPrimarySecondaryScore: selectByPrimarySecondary,
  Sum: reduce(v => v.reduce((a, b) => a + b, 0)),
  Min: reduce(minOf),
  Max: reduce(maxOf),
  Median: reduce(medianOf),
  WeightedAverage: weightedAverage,
  WeightedMajorityVote: weightedMajorityVote,
  Discretizer: discretizer,
  NormDiscrete: normDiscrete,
  MapValues: mapValues,
  LabelBinarizer: labelBinarizer,
  MultiLabelBinarizer: multiLabelBinarizer,
  FeatureHasher: featureHasher,
  FastICA: fastICA,
  FactorAnalysis: factorAnalysis,
  KernelPCA: kernelPCA,
  SparsePCA: sparsePCA,
  NMF: nmf,
  LatentDirichletAllocation: lda,
  MissingIndicator: missingIndicator,
  KNNImputer: knnImputer,
  AssociationRules: associationRules,
  // Python's str.lower(), Java's toLowerCase: full Unicode, final sigma included.
  Lowercase: stringMap(s => s.toLowerCase()),
  Trim: stringMap(trimAscii),
  // Each run of ASCII whitespace becomes one space; leading and trailing runs
  // are collapsed, not removed (Trim does that).
  NormalizeWhitespace: stringMap(s => s.replace(/[ \t\n\v\f\r]+/g, ' ')),
  StringReplace: stringReplace,
  RegexReplace: regexReplace,
};
