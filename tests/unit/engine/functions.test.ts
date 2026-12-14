// The omle.functions registry as engine/functions.ts evaluates it. The same
// cases are in omle-runtime's tests/test_expression_eval.cpp (Functions.*).

import { describe, test, expect } from 'vitest';
import { evalExpr } from '../../../src/engine/functions.js';
import { erf, erfc, ppnd16 } from '../../../src/engine/special.js';
import type { Expression } from '../../../src/ir.js';
import type { TensorData } from '../../../src/engine/ops.js';

const lit = (v: number | string | boolean): Expression => ({
  literal: typeof v === 'string' ? { string_value: v } : typeof v === 'boolean' ? { bool_value: v } : { double_value: v } });
const app = (fn: string, ...args: Expression[]): Expression => ({ apply: { function: `omle.functions.${fn}`, arguments: args } });
const ns = new Map<string, TensorData>([
  ['s', { dtype: 'STRING', shape: [1], data: ['ΣΙΣΥΦΟΣ'] }],
]);
const f = (fn: string, ...args: (number | string)[]) => evalExpr(app(fn, ...args.map(lit)), 0, ns);

describe('special functions', () => {
  test("erf and erfc agree with Python's math module", () => {
    const xs = [0, 1e-10, 0.3, 0.46875, 0.5, 1, 2, 3.9, 4, 5, 6, 10, 26, -0.3, -1, -5];
    const erfs = [0.0, 1.1283791670955125e-10, 0.32862675945912734, 0.4926134732179379, 0.5204998778130465,
      0.8427007929497148, 0.9953222650189527, 0.9999999652077514, 0.9999999845827421, 0.9999999999984626,
      1.0, 1.0, 1.0, -0.32862675945912734, -0.8427007929497148, -0.9999999999984626];
    const erfcs = [1.0, 0.999999999887162, 0.6713732405408727, 0.5073865267820621, 0.4795001221869535,
      0.15729920705028516, 0.0046777349810472645, 3.479224859723177e-08, 1.541725790028002e-08,
      1.537459794428035e-12, 2.1519736712498913e-17, 2.0884875837625446e-45, 5.663192408856143e-296,
      1.3286267594591274, 1.8427007929497148, 1.9999999999984626];
    xs.forEach((x, i) => {
      expect(erf(x)).toBeCloseTo(erfs[i]!, 15);
      expect(Math.abs(erfc(x) - erfcs[i]!)).toBeLessThanOrEqual(2e-16 * erfcs[i]! + 1e-300);
    });
  });
  test('inverse normal CDF', () => {
    expect(ppnd16(0.975)).toBeCloseTo(1.959963984540054, 14);
    expect(ppnd16(0)).toBe(-Infinity);
  });
});

describe('omle.functions', () => {
  test('mod has the sign of the dividend; division by zero is null', () => {
    expect([f('mod', 7, 3), f('mod', -7, 3), f('mod', 7, -3), f('mod', 5.5, 2)]).toEqual([1, -1, 1, 1.5]);
    expect(f('mod', 1, 0)).toBeNaN();
    expect(f('floordiv', -7, 2)).toBe(-4);
    expect(f('floordiv', 1, 0)).toBeNaN();
    expect(f('div', 1, 0)).toBeNaN();
  });

  test('nulls are strict, except in and / or and the null tests', () => {
    for (const [fn, ...a] of [['equal', NaN, 1], ['less_than', 1, NaN], ['not', NaN], ['xor', NaN, 0],
      ['min', NaN, 1], ['pow', 1, NaN], ['sign', NaN], ['if', NaN, 1, 2], ['log', 0]] as [string, ...number[]][])
      expect(f(fn, ...a)).toBeNaN();
    expect(f('and', NaN, 0)).toBe(0);
    expect(f('and', NaN, 1)).toBeNaN();
    expect(f('or', NaN, 1)).toBe(1);
    expect(f('or', NaN, 0)).toBeNaN();
    expect(f('hypot', Infinity, NaN)).toBe(Infinity);
    expect(f('isnull', NaN)).toBe(1);
  });

  test('round ties away from zero, rint to even', () => {
    expect([0.5, 1.5, 2.5, -0.5, -2.5].map(x => f('round', x))).toEqual([1, 2, 3, -1, -3]);
    expect([0.5, 1.5, 2.5, -1.5, -2.5].map(x => f('rint', x))).toEqual([0, 2, 2, -2, -2]);
  });

  test('variadic functions and membership', () => {
    expect([f('sum', 1, 2, 3), f('avg', 1, 2, 6), f('product', 2, 3, 4)]).toEqual([6, 3, 24]);
    expect([f('in', 2, 1, 2, 3), f('not_in', 2, 1, 2, 3), f('in', 'b', 'a', 'b')]).toEqual([1, 0, 1]);
    expect(f('in', NaN, 1)).toBeNaN();
    expect([f('threshold', 2, 1), f('clip', 5, 0, 1)]).toEqual([1, 1]);
  });

  test('distributions', () => {
    expect(f('erf', 0.5)).toBeCloseTo(0.5204998778130465, 15);
    expect(f('stdNormalPDF', 1)).toBeCloseTo(0.24197072451914337, 15);
    expect(f('stdNormalCDF', -1.5)).toBeCloseTo(0.06680720126885807, 15);
    expect(f('stdNormalIDF', 0.975)).toBeCloseTo(1.959963984540054, 12);
    expect(f('stdNormalIDF', 1.5)).toBeNaN();
    expect(f('normalPDF', 3, 1, 2)).toBeCloseTo(0.12098536225957168, 15);
    expect(f('normalCDF', 3, 1, 2)).toBeCloseTo(0.8413447460685429, 15);
    expect(f('normalIDF', 0.5, 1, 2)).toBeCloseTo(1, 15);
    expect(f('normalPDF', 3, 1, 0)).toBeNaN();
  });

  test('dates', () => {
    expect(f('dateDaysSinceYear', 0, 1970)).toBe(0);
    expect(f('dateDaysSinceYear', 19723, 2024)).toBe(0);
    expect(f('dateDaysSinceYear', 19723, 2000)).toBe(8766);
    expect(f('dateDaysSinceYear', 0, 1600)).toBe(135140);
    expect(f('dateSecondsSinceYear', 1704067261500, 2024)).toBe(61.5);
    expect(f('dateSecondsSinceMidnight', 3600)).toBe(3600);
  });

  test('cast', () => {
    expect([f('cast', ' 2.5', 'INT64'), f('cast', '-3', 'INT64'), f('cast', -2.7, 'INT32')]).toEqual([2, -3, -2]);
    expect(f('cast', 'x', 'FLOAT64')).toBeNaN();
    expect([0.001, 1e-7, 100000, 1.5e21, -2.5, 1, NaN].map(x => f('cast', x, 'STRING')))
      .toEqual(['0.001', '1e-7', '100000', '1.5e+21', '-2.5', '1', '']);
    expect(() => f('cast', 1)).toThrow(/target type/);
  });

  test('map_values: pairs, then an optional default; a null x stays null', () => {
    expect([1, 2, 7].map(x => f('map_values', x, 1, 10, 2, 20, -1))).toEqual([10, 20, -1]);
    expect(f('map_values', 7, 1, 10)).toBeNaN();
    expect(f('map_values', NaN, 1, 10, -1)).toBeNaN();
    expect(f('map_values', 'x', 'x', 'ex', '?')).toBe('ex');
  });

  test('strings', () => {
    expect(evalExpr(app('lower', { ref: { value: 's' } }), 0, ns)).toBe('σισυφος');
    expect(f('trim', '\t a b  ')).toBe('\t a b');
    // substring is 0-based, in code points; a negative start or length is null.
    expect([f('substring', 'a🙂bc', 1, 2), f('substring', 'abc', -1, 2), f('substring', 'abc', 5, 1)])
      .toEqual(['🙂b', '', '']);
    expect(f('length', 'a🙂')).toBe(2);
    expect(f('less_than', 'abc', 'abd')).toBe(1);
    expect(f('replace', 'a.b.a', '.', '')).toBe('aba');
    expect(f('if', NaN, 't', 'f')).toBe('');
  });

  test('an unknown function is an error', () => expect(() => f('no_such', 1)).toThrow(/no_such/));
});
