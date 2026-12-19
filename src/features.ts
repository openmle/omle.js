// An input's features (InputSpec.features): how its values are read before any
// node sees them. The rules omle.proto states on Feature, as omle-runtime
// applies them:
//
//   1. Missing: NaN, a null string (an empty string is an ordinary value),
//      or a value the domain marks MISSING.
//   2. Invalid: a value the domain marks INVALID, or one outside a discrete
//      domain listing VALID values.
//   3. Outlier: a numeric value outside every interval of a continuous domain.
//
// The result keeps the input's type.
// A missing or invalid result is NaN, or null for a STRING feature.
// INVALID_AS_MISSING and OUTLIER_AS_MISSING go on
// through the missing policy. A matrix input is replaced by its processed
// value, columns without a feature unchanged, and each feature is also
// published under its name; an [N] input's one feature is the input itself.

import type { Feature, InputSpec, OMLEModel, Scalar } from './ir.js';
import { scalarToNumber } from './ir.js';
import { expandFeatures } from './resolve.js';
import type { TensorData } from './engine/ops.js';
import { tensorCols } from './engine/ops.js';

export interface InputFeature {
  feature: Feature;
  /** The value it is published as: the input's name for an [N] input. */
  name: string;
  /** Its column in the input. */
  col: number;
}

export function isColumnInput(inp: InputSpec): boolean {
  return (inp.type?.shape ?? []).length <= 1;
}

/** An input's features, one per column, with the name and column each has. */
export function inputFeatures(inp: InputSpec): InputFeature[] {
  const features = inp.features ?? [];
  if (isColumnInput(inp)) return features.slice(0, 1).map(feature => ({ feature, name: inp.name, col: 0 }));
  return expandFeatures(features)
    .filter((f): f is Feature & { name: string } => typeof f.name === 'string' && f.name !== '')
    .map(feature => ({ feature, name: feature.name, col: feature.index ?? 0 }));
}

/** The values the inputs' features add to the graph: a matrix input's feature names. */
export function featureValueNames(model: OMLEModel): string[] {
  return (model.inputs ?? []).filter(i => !isColumnInput(i))
    .flatMap(i => inputFeatures(i).map(f => f.name));
}

// ── One value ────────────────────────────────────────────────────────────────

const isString = (s: Scalar | undefined) => s?.string_value !== undefined;

function nextToward(x: number, up: boolean): number {
  if (!Number.isFinite(x)) return x;
  if (x === 0) return up ? Number.MIN_VALUE : -Number.MIN_VALUE;
  const buf = new DataView(new ArrayBuffer(8));
  buf.setFloat64(0, x);
  const bits = buf.getBigInt64(0);
  buf.setBigInt64(0, (x > 0) === up ? bits + 1n : bits - 1n);
  return buf.getFloat64(0);
}

interface Interval { left: number; right: number; leftOpen: boolean; rightOpen: boolean }

const contains = (iv: Interval, v: number) =>
  !(iv.leftOpen ? v <= iv.left : v < iv.left) && !(iv.rightOpen ? v >= iv.right : v > iv.right);

function clampTo(iv: Interval, v: number): number {
  const lo = iv.leftOpen ? nextToward(iv.left, true) : iv.left;
  const hi = iv.rightOpen ? nextToward(iv.right, false) : iv.right;
  if (lo > hi) return (lo + hi) / 2;
  return v < lo ? lo : v > hi ? hi : v;
}

class Compiled<V> {
  valid = new Set<V>();
  invalid = new Set<V>();
  missing = new Set<V>();
}

/** A feature compiled once: its domain as sets and intervals, and its cast. */
class FeatureRule {
  readonly num = new Compiled<number>();
  readonly str = new Compiled<string>();
  readonly intervals: Interval[] = [];

  constructor(readonly f: Feature) {
    for (const dv of f.domain?.discrete?.values ?? []) {
      const set = dv.property === 'INVALID' ? 'invalid' : dv.property === 'MISSING' ? 'missing' : 'valid';
      if (isString(dv.value)) this.str[set].add(dv.value!.string_value!);
      else this.num[set].add(scalarToNumber(dv.value));
    }
    for (const iv of f.domain?.continuous?.intervals ?? []) {
      const c = iv.closure ?? 'OPEN_OPEN';
      this.intervals.push({
        left: iv.left_margin ? scalarToNumber(iv.left_margin) : -Infinity,
        right: iv.right_margin ? scalarToNumber(iv.right_margin) : Infinity,
        leftOpen: c !== 'CLOSED_OPEN' && c !== 'CLOSED_CLOSED',
        rightOpen: c !== 'OPEN_CLOSED' && c !== 'CLOSED_CLOSED',
      });
    }
  }

  private onMissing<V>(raw: V, none: V, repl: V, fromInvalid: boolean, invRepl: V): V {
    switch (this.f.missing_value_policy ?? 'MISSING_PROPAGATE') {
      case 'MISSING_AS_VALUE': return repl;
      case 'MISSING_AS_INVALID': return fromInvalid ? none : this.onInvalid(raw, none, repl, true, invRepl);
      default: return none;
    }
  }

  private onInvalid<V>(raw: V, none: V, repl: V, fromMissing: boolean, invRepl: V): V {
    switch (this.f.invalid_value_policy ?? 'INVALID_RETURN_INVALID') {
      case 'INVALID_AS_IS': return raw;
      case 'INVALID_AS_VALUE': return invRepl;
      case 'INVALID_AS_MISSING': return fromMissing ? none : this.onMissing(raw, none, repl, true, invRepl);
      default: return none;
    }
  }

  number(raw: number): number {
    const repl = scalarToNumber(this.f.missing_replacement_value);
    const invRepl = scalarToNumber(this.f.invalid_replacement_value);
    let v: number;
    if (Number.isNaN(raw) || this.num.missing.has(raw)) {
      v = this.onMissing(raw, NaN, repl, false, invRepl);
    } else if (this.num.invalid.has(raw) || (this.num.valid.size > 0 && !this.num.valid.has(raw))) {
      v = this.onInvalid(raw, NaN, repl, false, invRepl);
    } else if (this.intervals.length > 0 && !this.intervals.some(iv => contains(iv, raw))) {
      switch (this.f.outlier_value_policy ?? 'OUTLIER_AS_IS') {
        case 'OUTLIER_AS_MISSING': v = this.onMissing(raw, NaN, repl, false, invRepl); break;
        case 'OUTLIER_AS_EXTREME': {
          let best = NaN, dist = Infinity;
          for (const iv of this.intervals) {
            const c = clampTo(iv, raw);
            if (Math.abs(c - raw) < dist) { dist = Math.abs(c - raw); best = c; }
          }
          v = best;
          break;
        }
        default: v = raw;
      }
    } else {
      v = raw;
    }
    return v;
  }

  string(raw: string | null): string | null {
    const repl = this.f.missing_replacement_value?.string_value ?? null;
    const invRepl = this.f.invalid_replacement_value?.string_value ?? null;
    if (raw === null || this.str.missing.has(raw))
      return this.onMissing<string | null>(raw, null, repl, false, invRepl);
    if (this.str.invalid.has(raw) || (this.str.valid.size > 0 && !this.str.valid.has(raw)))
      return this.onInvalid<string | null>(raw, null, repl, false, invRepl);
    return raw;
  }
}

// ── The inputs ───────────────────────────────────────────────────────────────

/** Apply every input's features to the values in `namespace` (N rows). */
export function applyInputFeatures(model: OMLEModel, namespace: Map<string, TensorData>, N: number): void {
  for (const inp of model.inputs ?? []) {
    const feats = inputFeatures(inp);
    const src = namespace.get(inp.name);
    if (feats.length === 0 || !src) continue;
    const column = isColumnInput(inp);
    const cols = column ? 1 : tensorCols(src);
    const strings = src.dtype === 'STRING';
    const data = src.data as ArrayLike<unknown>;
    const whole: unknown[] | Float64Array = strings ? Array.from(data) : Float64Array.from(data as ArrayLike<number>, Number);
    for (const { feature, name, col } of feats) {
      if (col < 0 || col >= cols) continue;
      const rule = new FeatureRule(feature);
      const out: (string | null)[] | Float64Array = strings ? new Array<string | null>(N) : new Float64Array(N);
      for (let r = 0; r < N; r++) {
        const raw = data[r * cols + col];
        const v = strings ? rule.string(raw === null || raw === undefined ? null : String(raw))
          : rule.number(Number(raw));
        (out as unknown[])[r] = v;
        (whole as unknown[])[r * cols + col] = v;
      }
      if (column) {
        namespace.set(inp.name, { dtype: strings ? 'STRING' : 'FLOAT64', shape: [N], data: out } as TensorData);
      } else {
        namespace.set(name, { dtype: strings ? 'STRING' : 'FLOAT64', shape: [N], data: out } as TensorData);
      }
    }
    if (!column) namespace.set(inp.name, { ...src, dtype: strings ? 'STRING' : 'FLOAT64', data: whole } as TensorData);
  }
}
