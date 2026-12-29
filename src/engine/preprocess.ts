// Preprocessing operator implementations for omle.feature and omle.core ops.

import type { Node, Attribute } from '../ir.js';
import type { TensorData } from './ops.js';
import { tensorToData, tensorCols, sparseToData } from './ops.js';
import { evalExpr, unaryFunction } from './functions.js';
import { npInterp, ppnd16 } from './special.js';
import type { ResolvedModel } from '../resolve.js';

// ── Helpers ───────────────────────────────────────────────────────────────────

function getAttr(node: Node, name: string): Attribute | undefined {
  return (node.attributes ?? []).find(a => a.name === name);
}

function getTensorData(
  attr: Attribute | undefined,
  resolved: ResolvedModel,
): TensorData | null {
  if (!attr) return null;
  if (attr.tensor) return tensorToData(attr.tensor);
  if (attr.tensor_ref) {
    const entry = resolved.tensorIndex.get(attr.tensor_ref.id);
    if (entry?.dense) return tensorToData(entry.dense);
    if (entry?.sparse) return sparseToData(entry.sparse);
  }
  return null;
}

function getMatrixInput(
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
): { data: Float64Array; cols: number } {
  // Merge all inputs into a single [N, totalCols] matrix
  let totalCols = 0;
  for (const name of inputNames) {
    const td = namespace.get(name);
    totalCols += td ? tensorCols(td) : 0;
  }
  const data = new Float64Array(N * totalCols);
  let colOffset = 0;
  for (const name of inputNames) {
    const td = namespace.get(name);
    if (!td) continue;
    const cols = tensorCols(td);
    const src = td.data as Float64Array;
    for (let row = 0; row < N; row++) {
      for (let c = 0; c < cols; c++) {
        data[row * totalCols + colOffset + c] = src[row * cols + c];
      }
    }
    colOffset += cols;
  }
  return { data, cols: totalCols };
}

/**
 * Type-preserving view of the concatenated inputs, addressed by (row, col).
 *
 * getMatrixInput() copies everything into a Float64Array, which is what the
 * arithmetic operators want but turns a STRING column into NaN. A categorical
 * operator matches its input against a category list, so it needs the value
 * as stored -- narrowing "male" to NaN meant no category ever matched and the
 * encoder emitted an all-zero row.
 */
/** A fitted text table (stop words, a vocabulary, column names) as strings:
 * those hold no missing entries, and a null among them reads as "". */
function textList(data: ArrayLike<unknown>): string[] {
  return Array.from(data, v => (v === null || v === undefined ? '' : String(v)));
}

export function getMatrixCells(
  inputNames: string[],
  namespace: Map<string, TensorData>,
): { cell: (row: number, col: number) => number | string | null; cols: number } {
  const parts: { data: ArrayLike<unknown>; cols: number }[] = [];
  const partOfCol: number[] = [];
  const colInPart: number[] = [];
  for (const name of inputNames) {
    const td = namespace.get(name);
    if (!td) continue;
    const cols = tensorCols(td);
    const pi = parts.length;
    parts.push({ data: td.data as ArrayLike<unknown>, cols });
    for (let c = 0; c < cols; c++) {
      partOfCol.push(pi);
      colInPart.push(c);
    }
  }
  const cell = (row: number, col: number): number | string | null => {
    const pi = partOfCol[col];
    if (pi === undefined) return NaN;
    const p = parts[pi];
    const v = p.data[row * p.cols + colInPart[col]];
    if (v === null || v === undefined) return null;  // a null (missing) string
    return typeof v === 'string' ? v : Number(v);
  };
  return { cell, cols: partOfCol.length };
}

function publishMatrix(
  node: Node,
  data: Float64Array,
  N: number,
  cols: number,
  namespace: Map<string, TensorData>,
): void {
  // One output, however many inputs: their logical columns side by side.
  const out = (node.outputs ?? [])[0];
  if (out) namespace.set(out.name, { dtype: 'FLOAT64', shape: cols === 1 ? [N] : [N, cols], data });
}

// ── omle.text ─────────────────────────────────────────────────────────────

export function executeTokenizer(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
): void {
  const td = namespace.get(inputNames[0]);
  if (!td) return;
  const strings = td.data as string[];

  const lowercase = (node.attributes ?? []).find(a => a.name === 'lowercase')?.b ?? true;
  // Splits on ASCII whitespace only, Java's \s, as Spark does.
  // A null (missing) string gives no tokens.
  const tokenized = strings.map(s => s === null || s === undefined ? []
    : (lowercase ? s.toLowerCase() : s).split(/[ \t\n\v\f\r]+/).filter(t => t.length > 0));
  const maxLen = tokenized.reduce((m, toks) => Math.max(m, toks.length), 0);

  const out: string[] = [];
  for (const toks of tokenized) {
    for (let i = 0; i < maxLen; i++) out.push(toks[i] ?? '');
  }

  const outEntry = (node.outputs ?? [])[0];
  if (outEntry) {
    namespace.set(outEntry.name, {
      dtype: 'STRING',
      shape: maxLen === 1 ? [N] : [N, maxLen],
      data: out,
    });
  }
}

export function executeRegexTokenizer(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
): void {
  const td = namespace.get(inputNames[0]);
  if (!td) return;
  const strings = td.data as string[];

  const attrs     = node.attributes ?? [];
  let pattern     = attrs.find(a => a.name === 'pattern')?.s ?? '\\s+';
  const gaps      = attrs.find(a => a.name === 'gaps')?.b ?? true;
  const minLen    = attrs.find(a => a.name === 'min_token_length')?.i ?? 1;
  const lowercase = attrs.find(a => a.name === 'lowercase')?.b ?? true;
  const codePoints = (t: string) => [...t].length;

  // A (?u) word-run pattern, scikit-learn's (?u)\b\w\w+\b among them: its
  // tokens are the maximal runs of Unicode word characters (Python's \w: the
  // alphanumeric code points and '_') of at least k code points.
  const wordRun = gaps ? 0 : wordRunMinLength(pattern);
  // Otherwise (?u) is dropped and the classes are ASCII, as RE2 and Java have
  // them; the 'u' flag keeps a code point whole where the pattern allows it.
  if (pattern.startsWith('(?u)')) pattern = pattern.slice(4);
  const compile = (flags: string): RegExp => {
    try { return new RegExp(pattern, flags + 'u'); } catch { return new RegExp(pattern, flags); }
  };
  const re = wordRun > 0 ? /[\p{L}\p{N}_]+/gu : compile('g');

  const tokenized = strings.map(s => {
    if (s === null || s === undefined) return [];  // a null gives no tokens
    const text = lowercase ? s.toLowerCase() : s;
    const toks = gaps ? text.split(re) : (text.match(re) ?? []);
    return toks.filter(t => codePoints(t) >= Math.max(minLen, wordRun));
  });

  const maxLen = tokenized.reduce((m, toks) => Math.max(m, toks.length), 0);
  const out: string[] = [];
  for (const toks of tokenized) {
    for (let i = 0; i < maxLen; i++) out.push(toks[i] ?? '');
  }

  const outEntry = (node.outputs ?? [])[0];
  if (outEntry) {
    namespace.set(outEntry.name, {
      dtype: 'STRING',
      shape: maxLen === 1 ? [N] : [N, maxLen],
      data: out,
    });
  }
}

// k when pattern is a Unicode word-run pattern: (?u), an optional \b, k >= 1
// copies of \w with a + on the last, an optional \b; else 0.
function wordRunMinLength(pattern: string): number {
  const m = /^\(\?u\)(?:\\b)?((?:\\w)+)\+(?:\\b)?$/.exec(pattern);
  return m ? m[1]!.length / 2 : 0;
}

// Unpack a STRING tensor [N] or [N, M] into per-row token arrays (empty strings filtered).
function getStringRows(td: TensorData, N: number): string[][] {
  const data = td.data as string[];
  const cols = td.shape.length >= 2 ? (td.shape[1] ?? 1) : 1;
  const rows: string[][] = [];
  for (let row = 0; row < N; row++) {
    const toks: string[] = [];
    for (let c = 0; c < cols; c++) {
      const t = data[row * cols + c] ?? '';
      if (t.length > 0) toks.push(t);
    }
    rows.push(toks);
  }
  return rows;
}

function publishStringRows(
  node: Node,
  rows: string[][],
  N: number,
  namespace: Map<string, TensorData>,
): void {
  const maxLen = rows.reduce((m, r) => Math.max(m, r.length), 0);
  const out: string[] = [];
  for (const r of rows) {
    for (let i = 0; i < maxLen; i++) out.push(r[i] ?? '');
  }
  const outEntry = (node.outputs ?? [])[0];
  if (outEntry) {
    namespace.set(outEntry.name, {
      dtype: 'STRING',
      shape: maxLen <= 1 ? [N] : [N, maxLen],
      data: out,
    });
  }
}

export function executeNGram(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
): void {
  const td = namespace.get(inputNames[0]);
  if (!td) return;
  const nMin = (node.attributes ?? []).find(a => a.name === 'n_min')?.i ?? 1;
  const nMax = (node.attributes ?? []).find(a => a.name === 'n_max')?.i ?? nMin;
  const rows = getStringRows(td, N);

  const tokenized = rows.map(toks => {
    const ngrams: string[] = [];
    for (let n = nMin; n <= nMax; n++) {
      for (let i = 0; i <= toks.length - n; i++) {
        ngrams.push(toks.slice(i, i + n).join(' '));
      }
    }
    return ngrams;
  });
  publishStringRows(node, tokenized, N, namespace);
}

export function executeStopWordsRemover(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const td = namespace.get(inputNames[0]);
  if (!td) return;
  const stopAttr = (node.attributes ?? []).find(a => a.name === 'stop_words');
  const stopTd = getTensorData(stopAttr, resolved);
  const stopWords: string[] = stopTd
    ? textList(stopTd.data)
    : textList(stopAttr?.strings ?? []);
  const caseSensitive = (node.attributes ?? []).find(a => a.name === 'case_sensitive')?.b ?? false;

  const stopSet = new Set(caseSensitive ? stopWords : stopWords.map(w => w.toLowerCase()));
  const rows = getStringRows(td, N);
  const filtered = rows.map(toks =>
    toks.filter(t => !stopSet.has(caseSensitive ? t : t.toLowerCase()))
  );
  publishStringRows(node, filtered, N, namespace);
}

export function executeCountVectorizer(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const td = namespace.get(inputNames[0]);
  if (!td) return;
  const vocabAttr = (node.attributes ?? []).find(a => a.name === 'vocabulary');
  const vocabTd = getTensorData(vocabAttr, resolved);
  const vocab: string[] = vocabTd
    ? textList(vocabTd.data)
    : textList(vocabAttr?.strings ?? []);
  if (vocab.length === 0) return;
  const binary = (node.attributes ?? []).find(a => a.name === 'binary')?.b ?? false;

  const vocabIndex = new Map<string, number>(vocab.map((w, i) => [w, i]));
  const rows = getStringRows(td, N);
  const out = new Float64Array(N * vocab.length);
  for (let row = 0; row < N; row++) {
    for (const tok of rows[row]) {
      const idx = vocabIndex.get(tok);
      if (idx !== undefined) out[row * vocab.length + idx] += 1;
    }
    if (binary) {
      for (let j = 0; j < vocab.length; j++) {
        if (out[row * vocab.length + j] > 0) out[row * vocab.length + j] = 1;
      }
    }
  }
  publishMatrix(node, out, N, vocab.length, namespace);
}

// MurmurHash3_x86_32 on UTF-8 bytes (Spark's HashingTF uses seed 42,
// scikit-learn's HashingVectorizer seed 0).
const utf8 = new TextEncoder();

export function murmur3Hash(s: string, seed = 42): number {
  // TextEncoder: correct UTF-8 for every code point, surrogate pairs included.
  const bytes = utf8.encode(s);
  const c1 = 0xcc9e2d51, c2 = 0x1b873593;
  let h1 = seed | 0;
  const nblocks = Math.floor(bytes.length / 4);
  for (let i = 0; i < nblocks; i++) {
    let k1 = (bytes[i*4]) | (bytes[i*4+1] << 8) | (bytes[i*4+2] << 16) | (bytes[i*4+3] << 24);
    k1 = Math.imul(k1, c1) | 0;
    k1 = ((k1 << 15) | (k1 >>> 17)) | 0;
    k1 = Math.imul(k1, c2) | 0;
    h1 ^= k1;
    h1 = ((h1 << 13) | (h1 >>> 19)) | 0;
    h1 = (Math.imul(h1, 5) + 0xe6546b64) | 0;
  }
  let k1 = 0;
  const tail = bytes.length & 3, off = nblocks * 4;
  if (tail >= 3) k1 ^= bytes[off + 2] << 16;
  if (tail >= 2) k1 ^= bytes[off + 1] << 8;
  if (tail >= 1) {
    k1 ^= bytes[off];
    k1 = Math.imul(k1, c1) | 0;
    k1 = ((k1 << 15) | (k1 >>> 17)) | 0;
    k1 = Math.imul(k1, c2) | 0;
    h1 ^= k1;
  }
  h1 ^= bytes.length;
  h1 ^= (h1 >>> 16); h1 = Math.imul(h1, 0x85ebca6b) | 0;
  h1 ^= (h1 >>> 13); h1 = Math.imul(h1, 0xc2b2ae35) | 0;
  h1 ^= (h1 >>> 16);
  return h1;
}

export function executeHashingVectorizer(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
): void {
  const td = namespace.get(inputNames[0]);
  if (!td) return;
  const attrs = node.attributes ?? [];
  const numFeatures = attrs.find(a => a.name === 'num_features')?.i ?? 262144;
  const binary      = attrs.find(a => a.name === 'binary')?.b ?? false;
  // scikit-learn: a token whose signed hash is negative counts -1.
  const alternateSign = attrs.find(a => a.name === 'alternate_sign')?.b ?? false;
  // A model without hash_function, seed or index_rule predates them (0.1): it
  // was hashed with MurmurHash3, seed 42 and the non-negative remainder.
  const hashFn = attrs.find(a => a.name === 'hash_function')?.s ?? 'murmurhash3';
  if (hashFn !== 'murmurhash3')
    throw new Error(`HashingVectorizer: hash_function '${hashFn}' is not implemented`);
  const seed   = attrs.find(a => a.name === 'seed')?.i ?? 42;
  const absMod = (attrs.find(a => a.name === 'index_rule')?.s ?? 'non_negative_mod') === 'abs_mod';
  const indexOf = (h: number): number => {
    if (!absMod) return ((h % numFeatures) + numFeatures) % numFeatures;
    // scikit-learn: abs(h) % n; for h = INT_MIN, whose abs overflows int32,
    // (INT_MAX - (n - 1)) % n.
    if (h === -2147483648) return (2147483647 - (numFeatures - 1)) % numFeatures;
    return Math.abs(h) % numFeatures;
  };

  const rows = getStringRows(td, N);
  const out  = new Float64Array(N * numFeatures);
  for (let row = 0; row < N; row++) {
    for (const tok of rows[row]) {
      const h = murmur3Hash(tok, seed);
      const idx = indexOf(h);
      if (binary) out[row * numFeatures + idx] = 1;
      else        out[row * numFeatures + idx] += alternateSign && h < 0 ? -1 : 1;
    }
  }
  publishMatrix(node, out, N, numFeatures, namespace);
}

export function executeTfIdfTransformer(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const td = namespace.get(inputNames[0]);
  if (!td) return;
  const idfTd = getTensorData((node.attributes ?? []).find(a => a.name === 'idf'), resolved);
  if (!idfTd) return;
  const idf  = idfTd.data as Float64Array;
  const cols = td.shape.length >= 2 ? (td.shape[1] ?? 1) : 1;
  const src  = td.data as Float64Array | Float32Array;
  const out  = new Float64Array(N * cols);
  for (let row = 0; row < N; row++) {
    for (let c = 0; c < cols; c++) {
      out[row * cols + c] = Number(src[row * cols + c]) * (idf[c] ?? 0);
    }
  }
  publishMatrix(node, out, N, cols, namespace);
}

export function executeWord2Vec(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const td = namespace.get(inputNames[0]);
  if (!td) return;
  const attrs  = node.attributes ?? [];
  const vocabAttr = attrs.find(a => a.name === 'vocabulary');
  const vocabTd   = getTensorData(vocabAttr, resolved);
  const vocab: string[] = vocabTd ? textList(vocabTd.data) : textList(vocabAttr?.strings ?? []);
  const embTd = getTensorData(attrs.find(a => a.name === 'embeddings'), resolved);
  if (!embTd || vocab.length === 0) return;
  const emb    = embTd.data as Float64Array;
  const embDim = embTd.shape[1] ?? Math.round(emb.length / vocab.length);

  const vocabIndex = new Map<string, number>(vocab.map((w, i) => [w, i]));
  const rows = getStringRows(td, N);
  const out  = new Float64Array(N * embDim);
  for (let row = 0; row < N; row++) {
    const toks = rows[row].filter(t => vocabIndex.has(t));
    if (toks.length === 0) continue;
    for (const tok of toks) {
      const wi = vocabIndex.get(tok)!;
      for (let d = 0; d < embDim; d++) out[row * embDim + d] += emb[wi * embDim + d];
    }
    for (let d = 0; d < embDim; d++) out[row * embDim + d] /= toks.length;
  }
  publishMatrix(node, out, N, embDim, namespace);
}

// ── omle.core ──────────────────────────────────────────────────────────────

export function executeTakeSlots(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
): void {
  // Name-based selection: look up each named column directly from the namespace.
  // The composite executor populates the namespace with individual schema feature
  // entries so that string-keyed TakeSlots (from ColumnTransformer) can find them.
  const namesAttr = getAttr(node, 'names');
  const names: string[] = textList(namesAttr?.strings ?? []);
  if (names.length > 0) {
    const outCols = names.length;
    const out = new Float64Array(N * outCols);
    for (let ci = 0; ci < outCols; ci++) {
      const td = namespace.get(names[ci]);
      if (!td) throw new Error(`TakeSlots "${node.name}": unknown column "${names[ci]}"`);
      const src = td.data as Float64Array;
      const srcCols = tensorCols(td);
      for (let row = 0; row < N; row++) {
        out[row * outCols + ci] = src[row * srcCols];
      }
    }
    publishMatrix(node, out, N, outCols, namespace);
    return;
  }

  // Index-based selection.
  const indices: number[] = getAttr(node, 'indices')?.ints ?? [];
  if (indices.length === 0) return;
  // A missing input would shift later slots or silently produce NaNs.
  for (const name of inputNames) {
    if (!namespace.has(name)) throw new Error(`TakeSlots "${node.name}": unknown input "${name}"`);
  }
  if (namespace.get(inputNames[0]!)?.dtype === 'STRING') {
    const { data, cols } = gatherStrings('TakeSlots', inputNames, namespace, N, indices);
    publishStrings(node, data, N, cols, namespace);
    return;
  }

  const { data: inData, cols: inCols } = getMatrixInput(inputNames, namespace, N);
  const outCols = indices.length;
  const out = new Float64Array(N * outCols);
  for (let row = 0; row < N; row++) {
    for (let ci = 0; ci < outCols; ci++) {
      const srcCol = indices[ci] ?? 0;
      out[row * outCols + ci] = inData[row * inCols + srcCol];
    }
  }
  publishMatrix(node, out, N, outCols, namespace);
}

/** STRING logical columns side by side, or the ones `pick` lists; nulls kept. */
function gatherStrings(op: string, inputNames: string[], namespace: Map<string, TensorData>,
                       N: number, pick?: number[]): { data: (string | null)[]; cols: number } {
  if (!inputNames.every(n => namespace.get(n)?.dtype === 'STRING'))
    throw new Error(`omle.core/${op}: its inputs must all be strings or all numeric`);
  const { cell, cols } = getMatrixCells(inputNames, namespace);
  const sel = pick ?? Array.from({ length: cols }, (_, i) => i);
  for (const f of sel) if (f < 0 || f >= cols) throw new Error(`omle.core/${op}: slot ${f} is out of range`);
  const data: (string | null)[] = new Array(N * sel.length);
  for (let r = 0; r < N; r++) {
    sel.forEach((f, j) => { const v = cell(r, f); data[r * sel.length + j] = v === null ? null : String(v); });
  }
  return { data, cols: sel.length };
}

function publishStrings(node: Node, data: (string | null)[], N: number, cols: number,
                        namespace: Map<string, TensorData>): void {
  const out = (node.outputs ?? [])[0];
  if (out) namespace.set(out.name, { dtype: 'STRING', shape: cols === 1 ? [N] : [N, cols], data });
}

export function executeConcat(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
): void {
  if (namespace.get(inputNames[0]!)?.dtype === 'STRING') {
    const { data, cols } = gatherStrings('Concat', inputNames, namespace, N);
    publishStrings(node, data, N, cols, namespace);
    return;
  }
  const { data, cols } = getMatrixInput(inputNames, namespace, N);
  publishMatrix(node, data, N, cols, namespace);
}

export function executeDerive(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
): void {
  const exprAttr = getAttr(node, 'expr');
  if (!exprAttr?.expr) return;

  const expr = exprAttr.expr;

  // Detect simple unary function applied to a matrix reference
  // (e.g. FunctionTransformer log applied to whole matrix X)
  if (expr.apply?.arguments?.length === 1) {
    const arg = expr.apply.arguments[0];
    const mathFn = unaryFunction(expr.apply.function ?? '');
    if (mathFn && arg.ref) {
      const td = namespace.get(arg.ref.value ?? '');
      if (td) {
        const src = td.data as Float64Array;
        const cols = td.shape.length >= 2 ? td.shape.slice(1).reduce((a, b) => a * b, 1) : 1;
        const out = new Float64Array(src.length);
        for (let i = 0; i < src.length; i++) out[i] = mathFn(src[i]);
        publishMatrix(node, out, N, cols, namespace);
        return;
      }
    }
  }

  // A matrix first input [N, F]: the expression is evaluated once per column,
  // that input standing for the column (as omle-runtime's Derive does).
  const first = inputNames.length ? namespace.get(inputNames[0]!) : undefined;
  const firstCols = first && first.shape.length >= 2 ? first.shape.slice(1).reduce((a, b) => a * b, 1) : 1;
  if (first && firstCols > 1 && first.dtype !== 'STRING') {
    const src = first.data as ArrayLike<number>;
    const out = new Float64Array(N * firstCols);
    for (let c = 0; c < firstCols; c++) {
      const column = new Float64Array(N);
      for (let r = 0; r < N; r++) column[r] = Number(src[r * firstCols + c]);
      const scope = new Map(namespace);
      scope.set(inputNames[0]!, { dtype: 'FLOAT64', shape: [N], data: column });
      for (let r = 0; r < N; r++) out[r * firstCols + c] = Number(evalExpr(expr, r, scope));
    }
    publishMatrix(node, out, N, firstCols, namespace);
    return;
  }

  // General case: evaluate expression per row → single-column output
  const vals: (number | string)[] = new Array(N);
  for (let row = 0; row < N; row++) vals[row] = evalExpr(expr, row, namespace);

  if (vals.some(v => typeof v === 'string')) {
    const firstOutput = (node.outputs ?? [])[0];
    if (firstOutput) namespace.set(firstOutput.name, { dtype: 'STRING', shape: [N], data: vals.map(v => (typeof v === 'string' ? v : '')) });
    return;
  }
  const out = new Float64Array(N);
  for (let i = 0; i < N; i++) out[i] = vals[i] as number;
  publishMatrix(node, out, N, 1, namespace);
}

// ── omle.feature ───────────────────────────────────────────────────────────

export function executeBinarizer(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const threshAttr = getAttr(node, 'thresholds') ?? getAttr(node, 'threshold');
  const threshTd = threshAttr ? getTensorData(threshAttr, resolved) : null;
  const thresholds: Float64Array | null = threshTd ? (threshTd.data as Float64Array) : null;
  const fallback = threshAttr?.f64 ?? threshAttr?.f32 ?? 0;

  const { data: inData, cols } = getMatrixInput(inputNames, namespace, N);
  const out = new Float64Array(N * cols);
  for (let row = 0; row < N; row++) {
    for (let c = 0; c < cols; c++) {
      const thr = thresholds ? (thresholds[c] ?? thresholds[0] ?? fallback) : fallback;
      out[row * cols + c] = inData[row * cols + c] > thr ? 1 : 0;
    }
  }
  publishMatrix(node, out, N, cols, namespace);
}

export function executeMinMaxScaler(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const dataMin = getTensorData(getAttr(node, 'data_min'), resolved);
  const dataMax = getTensorData(getAttr(node, 'data_max'), resolved);
  if (!dataMin || !dataMax) return;
  // A floating-point attribute may be f32 or f64 (a float32 model's are f32).
  const fMin = getAttr(node, 'feature_range_min');
  const fMax = getAttr(node, 'feature_range_max');
  const rangeMin = fMin?.f64 ?? fMin?.f32 ?? 0;
  const rangeMax = fMax?.f64 ?? fMax?.f32 ?? 1;
  const scale = rangeMax - rangeMin;

  const { data: inData, cols } = getMatrixInput(inputNames, namespace, N);
  const mn = dataMin.data as Float64Array;
  const rng = dataMax.data as Float64Array;  // data_max attr stores data_range_ (max - min)
  const out = new Float64Array(N * cols);
  for (let row = 0; row < N; row++) {
    for (let c = 0; c < cols; c++) {
      const x = inData[row * cols + c];
      const r = rng[c] ?? 1;
      const norm = r !== 0 ? (x - (mn[c] ?? 0)) / r : 0;
      out[row * cols + c] = norm * scale + rangeMin;
    }
  }
  publishMatrix(node, out, N, cols, namespace);
}

export function executeMaxAbsScaler(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const scaleData = getTensorData(getAttr(node, 'scale'), resolved);
  if (!scaleData) return;
  const scale = scaleData.data as Float64Array;

  const { data: inData, cols } = getMatrixInput(inputNames, namespace, N);
  const out = new Float64Array(N * cols);
  for (let row = 0; row < N; row++) {
    for (let c = 0; c < cols; c++) {
      out[row * cols + c] = inData[row * cols + c] / (scale[c] ?? 1);
    }
  }
  publishMatrix(node, out, N, cols, namespace);
}

export function executeRobustScaler(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const centerData = getTensorData(getAttr(node, 'center'), resolved);
  const scaleData = getTensorData(getAttr(node, 'scale'), resolved);

  const { data: inData, cols } = getMatrixInput(inputNames, namespace, N);
  const center = centerData ? centerData.data as Float64Array : null;
  const scale = scaleData ? scaleData.data as Float64Array : null;

  const out = new Float64Array(N * cols);
  for (let row = 0; row < N; row++) {
    for (let c = 0; c < cols; c++) {
      let x = inData[row * cols + c];
      if (center) x -= center[c] ?? 0;
      if (scale) x /= (scale[c] ?? 1);
      out[row * cols + c] = x;
    }
  }
  publishMatrix(node, out, N, cols, namespace);
}

export function executeNormalizer(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
): void {
  const normType = getAttr(node, 'norm')?.s ?? 'l2';
  const pAttr = getAttr(node, 'p');
  const pGiven = pAttr ? Number(pAttr.f64 ?? pAttr.f32 ?? pAttr.i) : NaN;
  if (pAttr && !(pGiven >= 1)) throw new Error(`omle.feature/Normalizer: p must be >= 1, got ${pGiven}`);
  const zt = getAttr(node, 'zero_threshold');
  const zeroThreshold = zt ? Number(zt.f64 ?? zt.f32 ?? zt.i ?? 0) : 0;
  const p = pAttr ? pGiven : normType === 'l1' ? 1 : normType === 'max' ? Infinity : 2;
  const { data: inData, cols } = getMatrixInput(inputNames, namespace, N);
  const out = new Float64Array(N * cols);

  for (let row = 0; row < N; row++) {
    const base = row * cols;
    // A NaN makes the norm NaN, and the row then NaN, as omle-runtime has it.
    let norm = 0;
    if (p === 1) {
      for (let c = 0; c < cols; c++) norm += Math.abs(inData[base + c]);
    } else if (p === 2) {
      for (let c = 0; c < cols; c++) norm += inData[base + c] ** 2;
      norm = Math.sqrt(norm);
    } else if (p === Infinity) {
      for (let c = 0; c < cols; c++) norm = Math.max(norm, Math.abs(inData[base + c]));
    } else {
      for (let c = 0; c < cols; c++) norm += Math.abs(inData[base + c]) ** p;
      norm = norm ** (1 / p);
    }
    // A norm of 0, or below zero_threshold, leaves the row unchanged.
    const keep = norm === 0 || norm < zeroThreshold;
    for (let c = 0; c < cols; c++) out[base + c] = keep ? inData[base + c] : inData[base + c] / norm;
  }
  publishMatrix(node, out, N, cols, namespace);
}

export function executeOneHotEncoder(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const catAttr = getAttr(node, 'categories');
  const offAttr = getAttr(node, 'category_offsets');
  if (!catAttr) return;

  // Categories may be stored as an inline string list (attr.strings) or as a tensor.
  const catTd = getTensorData(catAttr, resolved);
  // Kept untyped: a STRING tensor decodes to string[], an INT64 tensor to a
  // numeric array, and matchCategory() handles both.
  const categories: ArrayLike<unknown> = catTd
    ? (catTd.data as ArrayLike<unknown>)
    : (catAttr.strings ?? []);
  if (categories.length === 0) return;

  // Offsets may be absent (Spark single-feature case) — default to one feature spanning all categories.
  const offTd = offAttr ? getTensorData(offAttr, resolved) : null;
  const offsets: number[] = offTd
    ? Array.from(offTd.data as Float64Array).map(Math.round)
    : [0, categories.length];

  const dropLast = getAttr(node, 'drop_last')?.b ?? false;

  const { cell, cols: inCols } = getMatrixCells(inputNames, namespace);

  const nFeatures = inCols;
  // Compute per-feature category counts, applying drop_last
  const featCats: number[] = [];
  for (let fi = 0; fi < nFeatures; fi++) {
    const nCats = (offsets[fi + 1] ?? categories.length) - (offsets[fi] ?? 0);
    featCats.push(dropLast ? Math.max(nCats - 1, 0) : nCats);
  }
  const outCols = featCats.reduce((s, c) => s + c, 0);

  // One output: each logical column's indicator block, side by side.
  const combined = new Float64Array(N * outCols);
  let outBase = 0;

  for (let fi = 0; fi < nFeatures; fi++) {
    const start = offsets[fi] ?? 0;
    const end = offsets[fi + 1] ?? categories.length;
    const keep = featCats[fi];
    for (let row = 0; row < N; row++) {
      const catIdx = matchCategory(cell(row, fi), categories, start, end);
      if (catIdx >= 0) {
        const c = catIdx - start;
        if (c < keep) combined[row * outCols + outBase + c] = 1;
      }
    }
    outBase += keep;
  }

  publishMatrix(node, combined, N, outCols, namespace);
}

export function matchCategory(
  val: number | string | null,
  cats: ArrayLike<unknown>,
  start: number,
  end: number,
): number {
  // A null string matches only a null category, how a framework that learns
  // missing as a category records it; otherwise it is unseen.
  if (val === null) {
    for (let i = start; i < end; i++) if (cats[i] === null) return i;
    return -1;
  }

  // Categories arrive either as a string list or as a numeric tensor -- an
  // INT64 `categories` tensor decodes to numbers. The previous version was
  // typed `cats: string[]`, stringified the probe and compared with ===, so a
  // numeric category could never match: 1 === "1" is false, and every model
  // whose categories were stored as integers one-hot encoded to all zeros.

  // Exact match on the value's own type first.
  for (let i = start; i < end; i++) {
    if (cats[i] === val) return i;
  }

  if (typeof val === 'string') {
    // String probe against a numeric category list.
    const n = Number(val);
    if (val.trim() !== '' && !Number.isNaN(n)) {
      for (let i = start; i < end; i++) {
        if (typeof cats[i] === 'number' && (cats[i] as number) === n) return i;
      }
    }
    return -1;
  }

  if (Number.isNaN(val)) {
    // Missing values: converters stringify a missing category with str(), so
    // it is stored as "nan". NaN !== NaN, so the exact pass above cannot find
    // a numeric NaN category either.
    for (let i = start; i < end; i++) {
      const c = cats[i];
      if (typeof c === 'string' && c.toLowerCase() === 'nan') return i;
      if (typeof c === 'number' && Number.isNaN(c)) return i;
    }
    return -1;
  }

  // Numeric probe against a string category list: str() may have produced
  // "3" or "3.0" for the same value.
  const intStr = String(Math.round(val));
  const floatStr = String(val);
  const dotStr = Number.isFinite(val) ? val.toFixed(1) : floatStr;
  for (let i = start; i < end; i++) {
    const c = cats[i];
    if (typeof c !== 'string') continue;
    if (c === intStr || c === floatStr || c === dotStr) return i;
  }
  return -1;
}

export function executeBucketizer(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const boundAttr = getAttr(node, 'boundaries');
  const offAttr = getAttr(node, 'boundary_offsets');
  if (!boundAttr || !offAttr) return;

  const boundTd = getTensorData(boundAttr, resolved);
  const offTd = getTensorData(offAttr, resolved);
  if (!boundTd || !offTd) return;

  const boundaries = boundTd.data as Float64Array;
  const offsets = Array.from(offTd.data as Float64Array).map(Math.round);

  const { data: inData, cols } = getMatrixInput(inputNames, namespace, N);
  const out = new Float64Array(N * cols);

  for (let fi = 0; fi < cols; fi++) {
    const start = offsets[fi] ?? 0;
    const end = offsets[fi + 1] ?? boundaries.length;
    for (let row = 0; row < N; row++) {
      const x = inData[row * cols + fi];
      // bisect_right: count how many boundaries are <= x... actually <= or <
      // sklearn uses digitize which is like searchsorted right
      let bin = 0;
      for (let bi = start; bi < end; bi++) {
        if (x >= (boundaries[bi] ?? Infinity)) bin++;
        else break;
      }
      out[row * cols + fi] = bin;
    }
  }
  publishMatrix(node, out, N, cols, namespace);
}

/**
 * PolynomialFeatures' terms without a powers attribute, as exponent vectors:
 * the constant once if includeBias, then for each degree d from
 * max(1, minDegree) to maxDegree every multiset of d input columns (every set
 * if interactionOnly) as a sorted index tuple, in lexicographic order —
 * scikit-learn's order: [1, x0, x1, x0², x0·x1, x1²] for two columns.
 */
export function polynomialPowers(
  nf: number, minDegree: number, maxDegree: number, interactionOnly: boolean, includeBias: boolean,
): number[][] {
  const out: number[][] = [];
  if (includeBias) out.push(new Array<number>(nf).fill(0));
  const idx: number[] = [];
  const gen = (first: number, remain: number): void => {
    if (remain === 0) {
      const e = new Array<number>(nf).fill(0);
      for (const f of idx) e[f]! += 1;
      out.push(e);
      return;
    }
    for (let f = first; f < nf; f++) {
      idx.push(f);
      gen(interactionOnly ? f + 1 : f, remain - 1);
      idx.pop();
    }
  };
  for (let d = Math.max(1, minDegree); d <= maxDegree; d++) gen(0, d);
  return out;
}

export function executePolynomialFeatures(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const { data: inData, cols: inCols } = getMatrixInput(inputNames, namespace, N);

  // powers [K, F] when present; otherwise scikit-learn's terms in its order.
  const powersAttr = getAttr(node, 'powers');
  const powersTd = powersAttr ? getTensorData(powersAttr, resolved) : null;
  let powers: ArrayLike<number>;
  let nOut: number;
  let nIn: number;
  if (powersTd) {
    const powersShape = powersTd.shape ?? [];
    nOut = powersShape[0] ?? 0;
    nIn = powersShape[1] ?? inCols;
    powers = powersTd.data as Float64Array;
  } else {
    const generated = polynomialPowers(
      inCols,
      Number(getAttr(node, 'min_degree')?.i ?? 0),
      Number(getAttr(node, 'max_degree')?.i ?? 2),
      getAttr(node, 'interaction_only')?.b ?? false,
      getAttr(node, 'include_bias')?.b ?? true,
    );
    nOut = generated.length;
    nIn = inCols;
    powers = generated.flat();
  }

  const out = new Float64Array(N * nOut);
  for (let row = 0; row < N; row++) {
    for (let oi = 0; oi < nOut; oi++) {
      let val = 1;
      for (let ii = 0; ii < nIn; ii++) {
        const p = powers[oi * nIn + ii] ?? 0;
        if (p !== 0) val *= Math.pow(inData[row * inCols + ii], p);
      }
      out[row * nOut + oi] = val;
    }
  }
  publishMatrix(node, out, N, nOut, namespace);
}

export function executePowerTransformer(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const method = getAttr(node, 'method')?.s ?? 'yeo_johnson';
  const standardize = getAttr(node, 'standardize')?.b ?? true;
  const lambdasTd = getTensorData(getAttr(node, 'lambdas'), resolved);
  const meanTd = standardize ? getTensorData(getAttr(node, 'mean'), resolved) : null;
  const scaleTd = standardize ? getTensorData(getAttr(node, 'scale'), resolved) : null;
  if (!lambdasTd) return;

  const lambdas = lambdasTd.data as Float64Array;
  const mean = meanTd ? meanTd.data as Float64Array : null;
  const scale = scaleTd ? scaleTd.data as Float64Array : null;

  const { data: inData, cols } = getMatrixInput(inputNames, namespace, N);
  const out = new Float64Array(N * cols);

  for (let row = 0; row < N; row++) {
    for (let c = 0; c < cols; c++) {
      const x = inData[row * cols + c];
      const lam = lambdas[c] ?? 0;
      let y = method === 'box_cox' ? boxCox(x, lam) : yeoJohnson(x, lam);
      if (standardize && mean && scale) {
        y = (y - (mean[c] ?? 0)) / (scale[c] ?? 1);
      }
      out[row * cols + c] = y;
    }
  }
  publishMatrix(node, out, N, cols, namespace);
}

function yeoJohnson(x: number, lam: number): number {
  const eps = 1e-10;
  if (x >= 0) {
    if (Math.abs(lam) < eps) return Math.log(x + 1);
    return (Math.pow(x + 1, lam) - 1) / lam;
  } else {
    const lam2 = 2 - lam;
    if (Math.abs(lam2) < eps) return -Math.log(-x + 1);
    return -(Math.pow(-x + 1, lam2) - 1) / lam2;
  }
}

function boxCox(x: number, lam: number): number {
  const eps = 1e-10;
  if (Math.abs(lam) < eps) return Math.log(x);
  return (Math.pow(x, lam) - 1) / lam;
}

export function executeQuantileTransformer(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const outputDist = getAttr(node, 'output_distribution')?.s ?? 'uniform';
  const quantilesTd = getTensorData(getAttr(node, 'quantiles'), resolved);
  const referencesTd = getTensorData(getAttr(node, 'references'), resolved);
  if (!quantilesTd || !referencesTd) return;

  // quantiles: [n_quantiles] — the quantile levels (0..1) = t.references_
  // references: [n_features, n_quantiles] — feature values at each level = t.quantiles_.T
  const quantiles = quantilesTd.data as Float64Array;
  const nQ = quantiles.length;
  const references = referencesTd.data as Float64Array;
  const refShape = referencesTd.shape ?? [];
  const nFeatures = refShape[0] ?? 1;

  const { data: inData, cols } = getMatrixInput(inputNames, namespace, N);
  const out = new Float64Array(N * cols);

  // scikit-learn's QuantileTransformer._transform_col, forward, as omle-runtime
  // has it: the mean of np.interp(x, values, levels) and -np.interp(-x,
  // -values[::-1], -levels[::-1]) (they differ where values repeat), then the
  // bounds, then for normal output norm.ppf, clipped. BOUNDS_THRESHOLD is
  // scikit-learn's.
  const BOUNDS = 1e-7;
  const clipMin = ppnd16(BOUNDS - Number.EPSILON), clipMax = ppnd16(1 - (BOUNDS - Number.EPSILON));
  const toNormal = outputDist === 'normal';
  const nv = new Float64Array(nQ), nl = new Float64Array(nQ);
  for (let fi = 0; fi < cols && fi < nFeatures; fi++) {
    const vals = references.subarray(fi * nQ, fi * nQ + nQ);
    for (let k = 0; k < nQ; k++) { nv[k] = -vals[nQ - 1 - k]!; nl[k] = -quantiles[nQ - 1 - k]!; }
    for (let row = 0; row < N; row++) {
      const x = inData[row * cols + fi]!;
      if (Number.isNaN(x)) { out[row * cols + fi] = x; continue; }
      let q = 0.5 * (npInterp(x, vals, quantiles, nQ) - npInterp(-x, nv, nl, nQ));
      const upper = toNormal ? x + BOUNDS > vals[nQ - 1]! : x === vals[nQ - 1];
      const lower = toNormal ? x - BOUNDS < vals[0]! : x === vals[0];
      if (upper) q = 1;
      if (lower) q = 0;
      if (toNormal) q = Math.min(clipMax, Math.max(clipMin, ppnd16(q)));
      out[row * cols + fi] = q;
    }
  }
  publishMatrix(node, out, N, cols, namespace);
}

/**
 * scipy's BSpline evaluation of the k+1 basis functions non-zero at x (its
 * find_interval and _deBoor_D), derivative order nu in {0, 1}. Returns the
 * interval l (h[a] is basis function l - k + a), or -1 outside [t[k], t[n]]
 * without extrapolation.
 */
function bsplineNonzero(t: ArrayLike<number>, nT: number, k: number, x: number,
                        extrapolate: boolean, nu: number, h: Float64Array): number {
  const n = nT - k - 1;
  if (!(x >= t[k]! && x <= t[n]!) && !extrapolate) return -1;
  let l = k;
  while (l < n - 1 && x >= t[l + 1]!) l++;
  const hh = new Float64Array(k + 1);
  h[0] = 1;
  for (let j = 1; j <= k - nu; j++) {
    hh.set(h.subarray(0, j));
    h[0] = 0;
    for (let m = 1; m <= j; m++) {
      const xb = t[l + m]!, xa = t[l + m - j]!;
      if (xb === xa) { h[m] = 0; continue; }
      const w = hh[m - 1]! / (xb - xa);
      h[m - 1]! += w * (xb - x);
      h[m] = w * (x - xa);
    }
  }
  for (let j = k - nu + 1; j <= k; j++) {
    hh.set(h.subarray(0, j));
    h[0] = 0;
    for (let m = 1; m <= j; m++) {
      const xb = t[l + m]!, xa = t[l + m - j]!;
      if (xb === xa) { h[m] = 0; continue; }
      const w = j * hh[m - 1]! / (xb - xa);
      h[m - 1]! -= w;
      h[m] = w;
    }
  }
  return l;
}

function bsplineAll(t: ArrayLike<number>, nT: number, k: number, x: number,
                    extrapolate: boolean, nu: number, nBasis: number): Float64Array {
  const out = new Float64Array(nBasis);
  const h = new Float64Array(k + 1);
  const l = bsplineNonzero(t, nT, k, x, extrapolate, nu, h);
  if (l < 0) return out.fill(NaN);
  for (let a = 0; a <= k; a++) {
    const b = l - k + a;
    if (b >= 0 && b < nBasis) out[b] = h[a]!;
  }
  return out;
}

/**
 * scikit-learn's SplineTransformer.transform (as omle-runtime's): inside
 * [t[degree], t[-degree-1]] the splines; outside, "constant" sets the first
 * (last) degree columns to their boundary values, "linear" continues them
 * along their boundary derivative (degree + 1 of them for degree <= 1),
 * "continue" extends the end polynomials, "periodic" wraps x (its first
 * degree splines absorbing the wrapped ones), "error" gives null. A missing x
 * gives null, or zeros with handle_missing = "zeros"; include_bias = false
 * drops each feature's last spline.
 */
export function executeSplineTransformer(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const knotsTd = getTensorData(getAttr(node, 'knots'), resolved);
  const degree = Number(getAttr(node, 'degree')?.i ?? 3);
  const includeBias = getAttr(node, 'include_bias')?.b ?? true;
  const mode = getAttr(node, 'extrapolation')?.s ?? 'constant';
  const zeros = getAttr(node, 'handle_missing')?.s === 'zeros';
  if (!knotsTd) throw new Error('SplineTransformer: knots are required');
  if (!['constant', 'linear', 'continue', 'periodic', 'error'].includes(mode))
    throw new Error(`SplineTransformer: unknown extrapolation '${mode}'`);

  const nT = knotsTd.shape?.[0] ?? 0;
  const nFeaturesKnots = knotsTd.shape?.[1] ?? 1;
  const knotsData = knotsTd.data as Float64Array;
  const n = nT - degree - 1;
  const periodic = mode === 'periodic';
  const nSplines = periodic ? n - degree : n;
  const nOut = includeBias ? nSplines : nSplines - 1;

  const { data: inData, cols } = getMatrixInput(inputNames, namespace, N);
  const nf = Math.min(cols, nFeaturesKnots);
  const outCols = nOut * nf;
  const out = new Float64Array(N * outCols);

  for (let fi = 0; fi < nf; fi++) {
    const t = new Float64Array(nT);
    for (let q = 0; q < nT; q++) t[q] = knotsData[q * nFeaturesKnots + fi]!;
    const xmin = t[degree]!, xmax = t[n]!;
    const fMin = bsplineAll(t, nT, degree, xmin, true, 0, n);
    const fMax = bsplineAll(t, nT, degree, xmax, true, 0, n);
    const fpMin = degree >= 1 ? bsplineAll(t, nT, degree, xmin, true, 1, n) : new Float64Array(n);
    const fpMax = degree >= 1 ? bsplineAll(t, nT, degree, xmax, true, 1, n) : new Float64Array(n);

    for (let row = 0; row < N; row++) {
      let x = inData[row * cols + fi]!;
      const spl = new Float64Array(nSplines);
      if (Number.isNaN(x)) {
        if (!zeros) spl.fill(NaN);
      } else if (mode === 'continue' || mode === 'error' || periodic) {
        if (periodic) {
          const period = xmax - xmin;
          x = period > 0 ? xmin + ((((x - xmin) % period) + period) % period) : 0;
        }
        const basis = bsplineAll(t, nT, degree, x, mode !== 'error', 0, n);
        for (let b = 0; b < n; b++) spl[b < nSplines ? b : b - nSplines]! += basis[b]!;
      } else if (x >= xmin && x <= xmax) {
        spl.set(bsplineAll(t, nT, degree, x, true, 0, n).subarray(0, nSplines));
      } else if (mode === 'constant') {
        for (let j = 0; j < degree && j < nSplines; j++) {
          if (x < xmin) spl[j] = fMin[j]!;
          else spl[nSplines - degree + j] = fMax[nSplines - degree + j]!;
        }
      } else {
        const dd = degree <= 1 ? degree + 1 : degree;
        for (let j = 0; j < dd && j < nSplines; j++) {
          if (x < xmin) spl[j] = fMin[j]! + (x - xmin) * fpMin[j]!;
          else { const q = nSplines - 1 - j; spl[q] = fMax[q]! + (x - xmax) * fpMax[q]!; }
        }
      }
      for (let b = 0; b < nOut; b++) out[row * outCols + fi * nOut + b] = spl[b]!;
    }
  }
  publishMatrix(node, out, N, outCols, namespace);
}

export function executeNormContinuous(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const origTd = getTensorData(getAttr(node, 'orig_points'), resolved);
  const normTd = getTensorData(getAttr(node, 'norm_points'), resolved);
  const offTd  = getTensorData(getAttr(node, 'point_offsets'), resolved);
  if (!origTd || !normTd) return;

  const orig    = origTd.data as Float64Array;
  const norm    = normTd.data as Float64Array;
  const offsets = offTd ? Array.from(offTd.data as Float64Array).map(Math.round) : [0, orig.length];

  const { data: inData, cols } = getMatrixInput(inputNames, namespace, N);
  const nFeatures = offsets.length > 1 ? offsets.length - 1 : 1;
  const out = new Float64Array(N * nFeatures);
  // The spec's default is as_is: extrapolate along the end segments.
  const treatment = getAttr(node, 'outlier_treatment')?.s ?? 'as_is';
  const missAttr = getAttr(node, 'map_missing_to');
  const miss = missAttr?.f64 ?? missAttr?.f32 ?? missAttr?.i ?? NaN;
  // y on the segment [lo, lo + 1], extended past its ends for as_is.
  const onSegment = (lo: number, x: number): number =>
    norm[lo] + (x - orig[lo]) / (orig[lo + 1] - orig[lo]) * (norm[lo + 1] - norm[lo]);

  for (let fi = 0; fi < nFeatures; fi++) {
    const start = offsets[fi] ?? 0;
    const end   = offsets[fi + 1] ?? orig.length;
    const inCol = Math.min(fi, cols - 1);
    for (let row = 0; row < N; row++) {
      const x = inData[row * cols + inCol];
      let y: number;
      if (Number.isNaN(x)) {
        y = miss;
      } else if (end - start === 0) {
        y = x;
      } else if (end - start === 1) {
        y = norm[start];
      } else if (x < orig[start] || x > orig[end - 1]) {
        // Only a value strictly beyond an end breakpoint is an outlier.
        const below = x < orig[start];
        if (treatment === 'as_extreme_values') y = norm[below ? start : end - 1];
        else if (treatment === 'as_missing_values') y = miss;
        else y = onSegment(below ? start : end - 2, x);
      } else {
        // Binary search for the segment holding x
        let lo = start, hi = end - 2;
        while (lo < hi) {
          const mid = (lo + hi) >> 1;
          if (orig[mid + 1] <= x) lo = mid + 1; else hi = mid;
        }
        y = onSegment(lo, x);
      }
      out[row * nFeatures + fi] = y;
    }
  }
  publishMatrix(node, out, N, nFeatures, namespace);
}

export function executeWeightedSum(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  // weights: a tensor, or a float list (as omle-runtime reads it).
  const weightsAttr = getAttr(node, 'weights');
  const weightsTd = getTensorData(weightsAttr, resolved);
  const weights: ArrayLike<number> = weightsTd ? (weightsTd.data as Float64Array)
    : (weightsAttr?.float64s ?? weightsAttr?.float32s ?? []).map(Number);
  // Several inputs of one shape: their weighted sum, element by element.
  if (inputNames.length > 1) {
    const ins = inputNames.map(n => namespace.get(n));
    const first = ins[0];
    if (!first) return;
    const width = first.shape.length >= 2 ? first.shape.slice(1).reduce((x, y) => x * y, 1) : 1;
    const sum = new Float64Array(N * width);
    ins.forEach((t, k) => {
      const d = t!.data as ArrayLike<number>;
      const w = weights[k] ?? 1;
      for (let i = 0; i < N * width; i++) sum[i] = sum[i]! + w * Number(d[i]);
    });
    publishMatrix(node, sum, N, width, namespace);
    return;
  }
  if (!weightsTd && !weights.length) return;
  const { data: inData, cols } = getMatrixInput(inputNames, namespace, N);
  const out = new Float64Array(N * cols);
  for (let row = 0; row < N; row++) {
    for (let c = 0; c < cols; c++) {
      out[row * cols + c] = inData[row * cols + c] * (weights[c] ?? 1);
    }
  }
  publishMatrix(node, out, N, cols, namespace);
}

export function executeImputer(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const fillTd = getTensorData(getAttr(node, 'fill_tensor'), resolved);
  const fills = fillTd ? fillTd.data : new Float64Array(0);
  // The spec's other form: one scalar fill_value for every column.
  const fillAttr = getAttr(node, 'fill_value');
  const fillValue = Number(fillAttr?.f64 ?? fillAttr?.f32 ?? fillAttr?.i ?? 0);

  // STRING inputs: a null (missing) string takes its column's fill, "" being
  // an ordinary value; a null fill leaves it null.
  const kinds = inputNames.map(n => namespace.get(n)?.dtype === 'STRING');
  if (kinds.some(k => k)) {
    if (!kinds.every(k => k)) throw new Error('omle.feature/Imputer: its inputs must all be strings or all numeric');
    const { cell, cols } = getMatrixCells(inputNames, namespace);
    const strFill = fillAttr?.s;
    const out: (string | null)[] = new Array(N * cols);
    for (let row = 0; row < N; row++) {
      for (let c = 0; c < cols; c++) {
        const v = cell(row, c);
        if (v !== null) { out[row * cols + c] = String(v); continue; }
        const f = fillTd ? (fills as ArrayLike<unknown>)[c] : strFill;
        out[row * cols + c] = f === null || f === undefined ? null : String(f);
      }
    }
    const o = (node.outputs ?? [])[0];
    if (o) namespace.set(o.name, { dtype: 'STRING', shape: inputNames.length === 1 ? namespace.get(inputNames[0]!)!.shape : [N, cols], data: out });
    return;
  }

  // One wide [N, F] output: the inputs' logical columns side by side.
  const { data, cols } = getMatrixInput(inputNames, namespace, N);
  const out = new Float64Array(N * cols);
  for (let row = 0; row < N; row++) {
    for (let c = 0; c < cols; c++) {
      const v = data[row * cols + c];
      out[row * cols + c] = isNaN(v) ? Number(fills[c] ?? fillValue) : v;
    }
  }
  publishMatrix(node, out, N, cols, namespace);
}

export function executePCA(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const compTd = getTensorData(getAttr(node, 'components'), resolved);
  if (!compTd) return;
  // components shape: [k, n_features]
  const k = compTd.shape[0] ?? 1;
  const nFeatures = compTd.shape[1] ?? (compTd.data.length / k);
  const comp = compTd.data as Float64Array;

  const meanTd = getTensorData(getAttr(node, 'mean'), resolved);
  const mean = meanTd?.data as Float64Array | undefined;

  const { data: inData, cols } = getMatrixInput(inputNames, namespace, N);
  const out = new Float64Array(N * k);

  for (let row = 0; row < N; row++) {
    for (let j = 0; j < k; j++) {
      let sum = 0;
      for (let i = 0; i < nFeatures; i++) {
        const x = inData[row * cols + i] - (mean?.[i] ?? 0);
        sum += x * comp[j * nFeatures + i];
      }
      out[row * k + j] = sum;
    }
  }
  publishMatrix(node, out, N, k, namespace);
}


// ── TruncatedSVD ──────────────────────────────────────────────────────────────

export function executeTruncatedSVD(
  node: Node,
  inputNames: string[],
  namespace: Map<string, TensorData>,
  N: number,
  resolved: ResolvedModel,
): void {
  const compData = getTensorData(getAttr(node, 'components'), resolved);
  if (!compData) return;

  // components shape: [n_components, n_features]
  const compShape = compData.shape;
  const nComponents = compShape.length >= 2 ? Number(compShape[0]) : 1;
  const nFeatures   = compShape.length >= 2 ? Number(compShape[1]) : compData.data.length;
  const comp = compData.data as Float64Array;

  const { data: inData, cols } = getMatrixInput(inputNames, namespace, N);
  if (cols !== nFeatures) return;  // shape mismatch

  // X_out = X @ components.T  →  shape [N, nComponents]
  const out = new Float64Array(N * nComponents);
  for (let row = 0; row < N; row++) {
    for (let c = 0; c < nComponents; c++) {
      let acc = 0;
      for (let k = 0; k < nFeatures; k++) {
        acc += inData[row * cols + k] * comp[c * nFeatures + k];
      }
      out[row * nComponents + c] = acc;
    }
  }
  publishMatrix(node, out, N, nComponents, namespace);
}
