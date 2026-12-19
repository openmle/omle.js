// An input's features (InputSpec.features), applied as omle-runtime applies them.

import { describe, test, expect } from 'vitest';
import { applyInputFeatures, featureValueNames } from '../../src/features.js';
import type { Feature, InputSpec, OMLEModel } from '../../src/ir.js';
import type { TensorData } from '../../src/engine/ops.js';

const column = (name: string, dtype: string, f: Feature): InputSpec =>
  ({ name, type: { dtype, shape: [-1] }, features: [f] }) as InputSpec;

function run(inputs: InputSpec[], values: Record<string, TensorData>): Map<string, TensorData> {
  const ns = new Map(Object.entries(values));
  applyInputFeatures({ inputs } as OMLEModel, ns, (Object.values(values)[0]!.shape[0])!);
  return ns;
}

const f64 = (data: number[], shape = [data.length]): TensorData =>
  ({ dtype: 'FLOAT64', shape, data: Float64Array.from(data) });

describe('input features', () => {
  test('INVALID_AS_MISSING and OUTLIER_AS_MISSING take the missing replacement', () => {
    const invalid = column('x', 'FLOAT64', {
      domain: { discrete: { values: [{ value: { double_value: -1 }, property: 'INVALID' }] } },
      invalid_value_policy: 'INVALID_AS_MISSING',
      missing_value_policy: 'MISSING_AS_VALUE', missing_replacement_value: { double_value: 9 },
    } as Feature);
    expect(Array.from(run([invalid], { x: f64([-1, 3]) }).get('x')!.data as Float64Array)).toEqual([9, 3]);

    const outlier = column('x', 'FLOAT64', {
      domain: { continuous: { intervals: [{ left_margin: { double_value: 0 }, right_margin: { double_value: 10 },
                                              closure: 'CLOSED_CLOSED' }] } },
      outlier_value_policy: 'OUTLIER_AS_MISSING',
      missing_value_policy: 'MISSING_AS_VALUE', missing_replacement_value: { double_value: 5 },
    } as Feature);
    expect(Array.from(run([outlier], { x: f64([20, 3]) }).get('x')!.data as Float64Array)).toEqual([5, 3]);
  });

  test('a MISSING_AS_INVALID / INVALID_AS_MISSING loop ends missing', () => {
    const f = column('x', 'FLOAT64', { missing_value_policy: 'MISSING_AS_INVALID',
                                       invalid_value_policy: 'INVALID_AS_MISSING' } as Feature);
    expect(Number.isNaN((run([f], { x: f64([NaN]) }).get('x')!.data as Float64Array)[0])).toBe(true);
  });

  test('a processed value keeps the input\'s type: no cast', () => {
    const f = column('x', 'FLOAT64', {} as Feature);
    expect((run([f], { x: f64([0.1]) }).get('x')!.data as Float64Array)[0]).toBe(0.1);
  });

  test('a null STRING is missing: the replacement, or null; "" is a value', () => {
    const repl = column('s', 'STRING', { missing_value_policy: 'MISSING_AS_VALUE',
                                         missing_replacement_value: { string_value: 'u' } } as Feature);
    expect(run([repl], { s: { dtype: 'STRING', shape: [2], data: ['', null] } }).get('s')!.data)
      .toEqual(['', 'u']);
    const keep = column('s', 'STRING', {} as Feature);
    expect(run([keep], { s: { dtype: 'STRING', shape: [1], data: [null] } }).get('s')!.data)
      .toEqual([null]);
  });

  test('a STRING value is missing only as the domain marks it; "" is a value', () => {
    const s = column('s', 'STRING', {
      domain: { discrete: { values: [{ value: { string_value: 'a' } }, { value: { string_value: 'b' } },
                                     { value: { string_value: '?' }, property: 'MISSING' }] } },
      missing_value_policy: 'MISSING_AS_VALUE', missing_replacement_value: { string_value: 'a' },
      invalid_value_policy: 'INVALID_AS_VALUE', invalid_replacement_value: { string_value: 'other' },
    } as Feature);
    const out = run([s], { s: { dtype: 'STRING', shape: [4], data: ['b', '?', 'z', ''] } }).get('s')!;
    expect(out.data).toEqual(['b', 'a', 'other', 'other']);
  });

  test('a matrix input is processed as a whole, each feature published too', () => {
    const X: InputSpec = { name: 'X', type: { dtype: 'FLOAT64', shape: [-1, 3] },
      features: [{ name: 'b', index: 1, missing_value_policy: 'MISSING_AS_VALUE',
                   missing_replacement_value: { double_value: 7 } }] } as InputSpec;
    const ns = run([X], { X: f64([1, NaN, 3], [1, 3]) });
    expect(Array.from(ns.get('X')!.data as Float64Array)).toEqual([1, 7, 3]);
    expect(Array.from(ns.get('b')!.data as Float64Array)).toEqual([7]);
    expect(featureValueNames({ inputs: [X] } as OMLEModel)).toEqual(['b']);
  });

  test('OUTLIER_AS_EXTREME clamps into an open interval', () => {
    const f = column('x', 'FLOAT64', {
      domain: { continuous: { intervals: [{ left_margin: { double_value: 0 }, right_margin: { double_value: 1 },
                                              closure: 'OPEN_OPEN' }] } },
      outlier_value_policy: 'OUTLIER_AS_EXTREME',
    } as Feature);
    const [lo, hi] = Array.from(run([f], { x: f64([-5, 5]) }).get('x')!.data as Float64Array);
    expect(lo).toBeGreaterThan(0);
    expect(lo).toBeLessThan(1e-300);
    expect(hi).toBeLessThan(1);
    expect(hi).toBeGreaterThan(1 - 1e-15);
  });
});
