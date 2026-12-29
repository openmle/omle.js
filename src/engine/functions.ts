// The omle.functions registry: Derive's expression language, row by row.
//
// A value is a number or a string. Null is NaN; a string has no null, and
// where a string-valued result would be null it is the empty string. Functions
// are strict (a null argument gives a null result) except where the registry
// says otherwise: and / or are three-valued, if and coalesce look at their
// arguments one by one, and the null tests answer for null. omle-runtime's
// expression evaluator computes the same, function for function.

import type { Expression } from '../ir.js';
import type { TensorData } from './ops.js';
import { erf, erfc, ppnd16 } from './special.js';

export type Value = number | string;
type NS = Map<string, TensorData>;

const NULL = NaN;
const isNull = (v: Value) => typeof v === 'number' && Number.isNaN(v);
const num = (v: Value): number => (typeof v === 'number' ? v : NaN);
const bool = (c: boolean) => (c ? 1 : 0);
const SQRT2 = Math.SQRT2;
const INV_SQRT_2PI = 0.3989422804014327;

// Days from 1970-01-01 to year-01-01 in the proleptic Gregorian calendar
// (Howard Hinnant's days_from_civil, for January 1), as omle-runtime has it.
function daysToYear(year: number): number {
  if (Number.isNaN(year)) return NULL;
  const y = Math.trunc(year) - 1;  // January counts in the previous March-based year
  const era = Math.trunc((y >= 0 ? y : y - 399) / 400);
  const yoe = y - era * 400;
  const doe = yoe * 365 + Math.trunc(yoe / 4) - Math.trunc(yoe / 100) + 306;
  return era * 146097 + doe - 719468;
}

/** ECMAScript's Number.prototype.toString, a null as the empty string. */
const numberString = (x: number) => (Number.isNaN(x) ? '' : String(x));

/** A number by its decimal text, the whole string; null when it is not one. */
function parseNumber(s: string): number {
  const t = s.replace(/^ +| +$/g, '');
  if (t === '' || !/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$|^[+-]?(Infinity|inf|nan|NaN)$/i.test(t)) return NULL;
  return Number(t.replace(/^([+-]?)inf$/i, '$1Infinity'));
}

// Code points, so lengths and positions are counted as the spec counts them.
const codePoints = (s: string) => Array.from(s);

function substring(s: string, start: number, len: number): string {
  if (Number.isNaN(start) || Number.isNaN(len) || start < 0 || len < 0) return '';
  const cps = codePoints(s);
  if (start >= cps.length) return '';
  const b = Math.floor(start);
  return cps.slice(b, Math.min(cps.length, b + Math.floor(len))).join('');
}

const trimSpaces = (s: string, left: boolean, right: boolean) => {
  let b = 0, e = s.length;
  if (left) while (b < e && s[b] === ' ') b++;
  if (right) while (e > b && s[e - 1] === ' ') e--;
  return s.slice(b, e);
};

function compare(x: Value, y: Value, test: (c: number) => boolean): number {
  if (typeof x === 'string' && typeof y === 'string')
    return bool(test(x < y ? -1 : x > y ? 1 : 0));  // UTF-16 order is code point order here
  const a = num(x), b = num(y);
  if (Number.isNaN(a) || Number.isNaN(b)) return NULL;
  return bool(test(a < b ? -1 : a > b ? 1 : 0));
}

function equal(x: Value, y: Value): number {
  if (typeof x === 'string' || typeof y === 'string') return bool(x === y);
  return isNull(x) || isNull(y) ? NULL : bool(x === y);
}

const and3 = (x: number, y: number) =>
  (x === 0 || y === 0) ? 0 : (Number.isNaN(x) || Number.isNaN(y)) ? NULL : 1;
const or3 = (x: number, y: number) =>
  ((!Number.isNaN(x) && x !== 0) || (!Number.isNaN(y) && y !== 0)) ? 1
    : (Number.isNaN(x) || Number.isNaN(y)) ? NULL : 0;

const strict2 = (f: (x: number, y: number) => number) => (x: number, y: number) =>
  Number.isNaN(x) || Number.isNaN(y) ? NULL : f(x, y);

// Functions of numbers, strict through IEEE arithmetic unless marked.
const UNARY: Record<string, (x: number) => number> = {
  neg: x => -x, negate: x => -x,
  abs: Math.abs,
  sqrt: x => (x >= 0 ? Math.sqrt(x) : NULL),
  exp: Math.exp, exp2: x => 2 ** x, expm1: Math.expm1,
  log: x => (x > 0 ? Math.log(x) : NULL),
  log2: x => (x > 0 ? Math.log2(x) : NULL),
  log10: x => (x > 0 ? Math.log10(x) : NULL),
  ln1p: Math.log1p, log1p: Math.log1p,
  sin: Math.sin, cos: Math.cos, tan: Math.tan,
  asin: Math.asin, acos: Math.acos, atan: Math.atan,
  sinh: Math.sinh, cosh: Math.cosh, tanh: Math.tanh,
  // Ties away from zero (Spark's ROUND); rint to even (Spark's RINT, BROUND).
  round: x => Math.sign(x) * Math.round(Math.abs(x)),
  rint: x => {
    const r = Math.round(x);
    return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
  },
  floor: Math.floor, ceil: Math.ceil, trunc: Math.trunc, cbrt: Math.cbrt,
  square: x => x * x,
  sign: x => (Number.isNaN(x) ? NULL : x > 0 ? 1 : x < 0 ? -1 : 0),
  not: x => (Number.isNaN(x) ? NULL : bool(x === 0)),
  logical_not: x => (Number.isNaN(x) ? NULL : bool(x === 0)),
  is_missing: x => bool(Number.isNaN(x)),
  isnull: x => bool(Number.isNaN(x)),
  is_not_missing: x => bool(!Number.isNaN(x)),
  sigmoid: x => 1 / (1 + Math.exp(-x)),
  relu: x => (Number.isNaN(x) ? NULL : x > 0 ? x : 0),
  softplus: x => Math.log1p(Math.exp(x)),
  erf,
  stdNormalPDF: x => INV_SQRT_2PI * Math.exp(-0.5 * x * x),
  stdNormalCDF: x => 0.5 * erfc(-x / SQRT2),
  stdNormalIDF: p => (p >= 0 && p <= 1 ? ppnd16(p) : NULL),
  dateSecondsSinceMidnight: x => x,
};

const BINARY: Record<string, (x: number, y: number) => number> = {
  add: (x, y) => x + y, sub: (x, y) => x - y, subtract: (x, y) => x - y,
  mul: (x, y) => x * y, multiply: (x, y) => x * y,
  div: (x, y) => (y !== 0 ? x / y : NULL), divide: (x, y) => (y !== 0 ? x / y : NULL),
  floordiv: strict2((x, y) => (y === 0 ? NULL : Math.floor(x / y))),
  // The remainder with the sign of x: C's fmod, Java's and Spark SQL's %.
  mod: strict2((x, y) => (y === 0 ? NULL : x % y)),
  pow: strict2((x, y) => x ** y),
  min: strict2(Math.min), max: strict2(Math.max),
  hypot: Math.hypot,  // infinite when either argument is, even with a NaN
  atan2: Math.atan2,
  threshold: strict2((x, y) => bool(x > y)),
  and: and3, or: or3, logical_and: and3, logical_or: or3,
  xor: strict2((x, y) => bool((x !== 0) !== (y !== 0))),
  dateDaysSinceYear: (x, y) => x - daysToYear(y),
  dateSecondsSinceYear: (x, y) => (x - daysToYear(y) * 86400000) / 1000,
  fill_missing: (x, y) => (Number.isNaN(x) ? y : x),
  replace_missing: (x, y) => (Number.isNaN(x) ? y : x),
};

const TERNARY: Record<string, (x: number, y: number, z: number) => number> = {
  clip: (x, lo, hi) => (Number.isNaN(x) || Number.isNaN(lo) || Number.isNaN(hi) ? NULL : Math.max(lo, Math.min(x, hi))),
  clamp: (x, lo, hi) => (Number.isNaN(x) || Number.isNaN(lo) || Number.isNaN(hi) ? NULL : Math.max(lo, Math.min(x, hi))),
  normalPDF: (x, m, s) => (s > 0 ? INV_SQRT_2PI / s * Math.exp(-0.5 * ((x - m) / s) ** 2) : NULL),
  normalCDF: (x, m, s) => (s > 0 ? 0.5 * erfc(-(x - m) / (s * SQRT2)) : NULL),
  normalIDF: (p, m, s) => (s > 0 && p >= 0 && p <= 1 ? m + s * ppnd16(p) : NULL),
};

const COMPARISONS: Record<string, (c: number) => boolean> = {
  less_than: c => c < 0, less: c => c < 0, less_or_equal: c => c <= 0,
  greater_than: c => c > 0, greater: c => c > 0, greater_or_equal: c => c >= 0,
};

/** The function's base name: the namespace prefix dropped. */
const baseName = (fn: string) => (fn.startsWith('omle.functions.') ? fn.slice('omle.functions.'.length) : fn);

/** A one-argument numeric function, for Derive applied to a whole matrix. */
export function unaryFunction(fn: string): ((x: number) => number) | undefined {
  return UNARY[baseName(fn)];
}

function literal(e: Expression): Value | undefined {
  const s = e.literal;
  if (!s) return undefined;
  if (s.string_value !== undefined) return s.string_value;
  const v = s.double_value ?? s.float_value ?? s.int_value ??
    (s.bool_value === undefined ? undefined : s.bool_value ? 1 : 0);
  return v === undefined ? NULL : Number(v);
}

function ref(name: string, row: number, ns: NS): Value {
  const td = ns.get(name);
  if (!td) throw new Error(`expression: "${name}" is not defined`);
  const cols = td.shape.length >= 2 ? td.shape.slice(1).reduce((a, b) => a * b, 1) : 1;
  const v = (td.data as ArrayLike<unknown>)[row * cols];
  if (v === null || v === undefined) return td.dtype === 'STRING' ? '' : NULL;
  if (typeof v === 'string') return v;
  if (typeof v === 'boolean') return v ? 1 : 0;
  return Number(v);
}

// The calls whose operands are numbers. A FLOAT32 literal in one of them
// sets its precision (format 0.6.2): the other operands and the result are
// rounded to float32. This engine computes in float64, which a FLOAT64
// literal needs nothing more for.
const NUMERIC_CALLS = new Set([
  'add', 'sub', 'mul', 'div', 'floordiv', 'mod', 'neg', 'abs', 'sum', 'avg', 'product', 'pow',
  'sqrt', 'exp', 'log', 'log2', 'log10', 'ln1p', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan',
  'sinh', 'cosh', 'tanh', 'expm1', 'hypot', 'round', 'rint', 'floor', 'ceil', 'sign', 'threshold',
  'min', 'max', 'clip', 'equal', 'not_equal', 'less_than', 'less_or_equal', 'greater_than',
  'greater_or_equal', 'erf', 'stdNormalPDF', 'stdNormalCDF', 'stdNormalIDF', 'normalPDF',
  'normalCDF', 'normalIDF',
]);

/** 32 when a numeric call has FLOAT32 literals and no FLOAT64 one, 64 when it
 * has a FLOAT64 literal, else 0. */
export function literalWidth(fn: string, args: Expression[]): 0 | 32 | 64 {
  if (!NUMERIC_CALLS.has(baseName(fn))) return 0;
  let w: 0 | 32 | 64 = 0;
  for (const a of args) {
    if (a.literal?.double_value !== undefined) w = 64;
    else if (a.literal?.float_value !== undefined && w === 0) w = 32;
  }
  return w;
}

export function evalExpr(expr: Expression, row: number, ns: NS): Value {
  if (expr.apply && literalWidth(expr.apply.function ?? '', expr.apply.arguments ?? []) === 32) {
    const v = evalCall(expr, row, ns, true);
    return typeof v === 'number' ? Math.fround(v) : v;
  }
  return evalCall(expr, row, ns, false);
}

function evalCall(expr: Expression, row: number, ns: NS, narrow: boolean): Value {
  const lit = literal(expr);
  if (lit !== undefined) return lit;
  if (expr.ref) return ref(expr.ref.value ?? '', row, ns);
  if (!expr.apply) throw new Error('expression: empty');
  const fn = baseName(expr.apply.function ?? '');
  const args = expr.apply.arguments ?? [];
  const arg = (i: number) => {
    const v = evalExpr(args[i]!, row, ns);
    return narrow && !args[i]!.literal && typeof v === 'number' ? Math.fround(v) : v;
  };
  const all = () => args.map((_, i) => arg(i));

  switch (fn) {
    case 'if': {
      if (args.length !== 3) break;
      const c = num(arg(0));
      if (Number.isNaN(c)) return typeof arg(1) === 'string' ? '' : NULL;  // null condition
      return c !== 0 ? arg(1) : arg(2);
    }
    case 'coalesce': {
      for (let i = 0; i < args.length; i++) { const v = arg(i); if (!isNull(v)) return v; }
      return NULL;
    }
    case 'sum': case 'avg': case 'product': {
      if (args.length === 0) break;
      const v = all().map(num);
      if (fn === 'product') return v.reduce((a, b) => a * b, 1);
      const s = v.reduce((a, b) => a + b, 0);
      return fn === 'avg' ? s / v.length : s;
    }
    case 'in': case 'not_in': {
      if (args.length < 2) break;
      const x = arg(0);
      if (isNull(x)) return NULL;
      const found = args.slice(1).some((_, i) => arg(i + 1) === x);
      return bool(found === (fn === 'in'));
    }
    case 'equal': if (args.length === 2) return equal(arg(0), arg(1)); break;
    case 'not_equal': if (args.length === 2) { const e = equal(arg(0), arg(1)); return Number.isNaN(e) ? e : 1 - e; } break;
    case 'map_values': {
      if (args.length < 3) break;
      const x = arg(0);
      const pairs = Math.floor((args.length - 1) / 2);
      const hasDefault = (args.length - 1) % 2 === 1;
      const stringResult = [...Array(pairs).keys()].some(p => typeof arg(2 + 2 * p) === 'string') ||
        (hasDefault && typeof arg(args.length - 1) === 'string');
      if (isNull(x)) return stringResult ? '' : NULL;
      for (let p = 0; p < pairs; p++)
        if (arg(1 + 2 * p) === x) return arg(2 + 2 * p);
      return hasDefault ? arg(args.length - 1) : stringResult ? '' : NULL;
    }
    case 'cast': {
      const t = args.length === 2 ? literal(args[1]!) : undefined;
      if (typeof t !== 'string') throw new Error('expression: cast needs a target type literal');
      const to = t.toUpperCase();
      const x = arg(0);
      if (to === 'STRING') return typeof x === 'string' ? x : numberString(x);
      const v = typeof x === 'string' ? parseNumber(x) : x;
      if (Number.isNaN(v)) return NULL;
      if (/^U?INT/.test(to)) return Math.trunc(v);
      if (to === 'FLOAT32') return Math.fround(v);
      if (to === 'BOOL') return bool(v !== 0);
      if (to === 'FLOAT64' || to === 'FLOAT16') return v;
      throw new Error(`expression: cast to ${to} is not supported`);
    }
    // Strings
    case 'concat': return all().map(v => (typeof v === 'string' ? v : numberString(v))).join('');
    case 'lower': if (args.length === 1) return String(arg(0)).toLowerCase(); break;
    case 'upper': if (args.length === 1) return String(arg(0)).toUpperCase(); break;
    case 'trim': case 'ltrim': case 'rtrim':
      if (args.length === 1) return trimSpaces(String(arg(0)), fn !== 'rtrim', fn !== 'ltrim');
      break;
    case 'length': case 'char_length': {
      if (args.length !== 1) break;
      const s = arg(0);
      return typeof s === 'string' ? codePoints(s).length : NULL;
    }
    case 'substring': case 'substr':
      if (args.length === 2 || args.length === 3)
        return substring(String(arg(0)), num(arg(1)), args.length === 3 ? num(arg(2)) : Infinity);
      break;
    case 'replace': {
      if (args.length !== 3) break;
      const s = String(arg(0)), from = String(arg(1)), to = String(arg(2));
      return from === '' ? s : s.split(from).join(to);
    }
    case 'leaky_relu': {
      const x = num(arg(0)), a = args.length >= 2 ? num(arg(1)) : 0.01;
      return x > 0 ? x : a * x;
    }
    default: break;
  }
  if (COMPARISONS[fn] && args.length === 2) return compare(arg(0), arg(1), COMPARISONS[fn]!);
  if (UNARY[fn] && args.length === 1) return UNARY[fn]!(num(arg(0)));
  if (BINARY[fn] && args.length === 2) return BINARY[fn]!(num(arg(0)), num(arg(1)));
  if (TERNARY[fn] && args.length === 3) return TERNARY[fn]!(num(arg(0)), num(arg(1)), num(arg(2)));
  throw new Error(`expression: function '${fn}' with ${args.length} argument(s) is not implemented`);
}
