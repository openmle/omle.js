// The operators without a structured body (engine/operators.ts), each run as a
// one-node model. FastICA, FactorAnalysis, KernelPCA, NMF, LDA, KNNImputer,
// MissingIndicator, FeatureHasher, MapValues, AssociationRules and the
// weighted votes were also checked against scikit-learn and Spark on
// converted models.

import { describe, test, expect } from 'vitest';
import { Engine } from '../../../src/engine/executor.js';
import { javaDoubleString } from '../../../src/engine/operators.js';
import type { Attribute, OMLEModel } from '../../../src/ir.js';

type In = { dtype: string; shape: number[]; data: unknown[] };
const f64 = (shape: number[], data: number[]): In => ({ dtype: 'FLOAT64', shape, data });
const strs = (shape: number[], data: string[]): In => ({ dtype: 'STRING', shape, data });

function run(op: string, inputs: Record<string, In>, attributes: Attribute[] = [], outputs = ['y']) {
  const model = {
    inputs: Object.keys(inputs).map(name => ({ name })),
    outputs: outputs.map(name => ({ name })),
    nodes: [{ name: 'n', domain: 'omle.core', op, attributes,
              inputs: Object.keys(inputs).map(name => ({ name: { value: name } })),
              outputs: outputs.map(name => ({ name })) }],
  } as unknown as OMLEModel;
  const feed = Object.fromEntries(Object.entries(inputs).map(([k, v]) =>
    [k, { ...v, data: v.dtype === 'FLOAT64' ? new Float64Array(v.data as number[]) : v.data }]));
  return new Engine(model).run(feed as never);
}
const vals = (o: ReturnType<typeof run>, name = 'y') => Array.from(o[name]!.data as ArrayLike<unknown>);
const tensor = (shape: number[], data: number[]) =>
  ({ tensor: { type: { dtype: 'FLOAT64' as const, shape }, float64_data: data } });

describe('omle.core', () => {
  test('an operator omle.js does not implement is an error, not a pass-through', () =>
    expect(() => run('NoSuchOp', { x: f64([1], [1]) })).toThrow(/NoSuchOp is not implemented/));

  test('Identity', () => expect(vals(run('Identity', { x: f64([2], [1, 2]) }))).toEqual([1, 2]));

  test('Cast: integers round half away from zero, float32 rounds', () => {
    expect(vals(run('Cast', { x: f64([4], [2.5, -2.5, 1.4, NaN]) }, [{ name: 'output_dtype', s: 'INT64' }])))
      .toEqual([3, -3, 1, NaN]);
    expect(vals(run('Cast', { x: f64([1], [0.1]) }, [{ name: 'output_dtype', s: 'FLOAT32' }])))
      .toEqual([Math.fround(0.1)]);
  });

  test('Split along the last dimension', () => {
    const o = run('Split', { x: f64([2, 3], [1, 2, 3, 4, 5, 6]) }, [{ name: 'sections', ints: [1, 2] }], ['a', 'b']);
    expect(vals(o, 'a')).toEqual([1, 4]);
    expect(vals(o, 'b')).toEqual([2, 3, 5, 6]);
    expect(o['b']!.shape).toEqual([2, 2]);
  });

  test('Reshape keeps N', () => {
    const o = run('Reshape', { x: f64([2, 4], [1, 2, 3, 4, 5, 6, 7, 8]) }, [{ name: 'new_shape', ints: [-1, 2, 2] }]);
    expect(o['y']!.shape).toEqual([2, 2, 2]);
    expect(() => run('Reshape', { x: f64([2, 4], [1, 2, 3, 4, 5, 6, 7, 8]) }, [{ name: 'new_shape', ints: [-1, 3] }]))
      .toThrow(/does not hold/);
  });

  test('Select picks a candidate per row', () => {
    const o = run('Select', { s: f64([3], [1, 0, 1]), a: f64([3], [10, 20, 30]), b: f64([3], [-1, -2, -3]) });
    expect(vals(o)).toEqual([-1, 20, -3]);
    expect(() => run('Select', { s: f64([1], [2]), a: f64([1], [1]), b: f64([1], [2]) })).toThrow(/outside/);
  });

  test('Clip', () =>
    expect(vals(run('Clip', { x: f64([4], [-5, 0.5, 5, NaN]) }, [{ name: 'min', f64: 0 }, { name: 'max', f64: 1 }])))
      .toEqual([0, 0.5, 1, NaN]));

  test('SelectByPrimarySecondaryScore: primary, then secondary, then the smaller index', () => {
    const o = run('SelectByPrimarySecondaryScore', {
      p: f64([3, 3], [1, 3, 3, 2, 2, 0, 5, 5, 5]), s: f64([3, 3], [0, 1, 2, 1, 1, 9, 0, 0, 0]) });
    expect(vals(o)).toEqual([2, 0, 0]);
  });

  test('Sum, Min, Max, Median, WeightedAverage', () => {
    const ins = { a: f64([2], [1, 6]), b: f64([2], [4, 2]), c: f64([2], [3, 9]), d: f64([2], [2, 7]) };
    expect(vals(run('Sum', ins))).toEqual([10, 24]);
    expect(vals(run('Min', ins))).toEqual([1, 2]);
    expect(vals(run('Max', ins))).toEqual([4, 9]);
    // Four values: the mean of the two middle ones.
    expect(vals(run('Median', ins))).toEqual([2.5, 6.5]);
    expect(vals(run('WeightedAverage', { a: f64([1], [1]), b: f64([1], [4]) }, [{ name: 'weights', float64s: [3, 1] }])))
      .toEqual([1.75]);
  });

  test('WeightedMajorityVote: the heaviest label, a tie to the smaller', () => {
    const ins = { a: f64([2], [1, 1]), b: f64([2], [0, 2]), c: f64([2], [0, 0]) };
    expect(vals(run('WeightedMajorityVote', ins, [{ name: 'weights', float64s: [3, 1, 1] }]))).toEqual([1, 1]);
    expect(vals(run('WeightedMajorityVote', ins, [{ name: 'weights', float64s: [1, 1, 1] }]))).toEqual([0, 0]);
  });
});

describe('omle.feature', () => {
  test("PolynomialFeatures without powers: scikit-learn's terms and order, the constant once", () => {
    const x = f64([1, 3], [2, 3, 5]);
    const cases: [number, number, boolean, boolean, number[]][] = [
      [0, 2, true, false, [1, 2, 3, 5, 4, 6, 10, 9, 15, 25]],
      [1, 3, false, false, [2, 3, 5, 4, 6, 10, 9, 15, 25, 8, 12, 20, 18, 30, 50, 27, 45, 75, 125]],
      [2, 3, true, true, [1, 6, 10, 15, 30]],
      [2, 2, true, false, [1, 4, 6, 10, 9, 15, 25]],
    ];
    for (const [min, max, bias, inter, expected] of cases) {
      const o = run('PolynomialFeatures', { x }, [
        { name: 'min_degree', i: min }, { name: 'max_degree', i: max },
        { name: 'include_bias', b: bias }, { name: 'interaction_only', b: inter }]);
      expect(vals(o)).toEqual(expected);
      expect(o['y']!.shape).toEqual([1, expected.length]);
    }
  });

  test('PolynomialFeatures with powers', () =>
    expect(vals(run('PolynomialFeatures', { x: f64([1, 2], [2, 3]) },
                    [{ name: 'powers', ...tensor([3, 2], [0, 0, 2, 1, 0, 3]) }]))).toEqual([1, 12, 27]));

  test('Discretizer: intervals per column, default and missing values', () => {
    const o = run('Discretizer', { a: f64([4], [0, 1, 5, NaN]), b: f64([4], [0, 1, 2, 3]) }, [
      { name: 'bin_left', ...tensor([3], [0, 1, 0]) }, { name: 'bin_right', ...tensor([3], [1, 5, 2]) },
      { name: 'left_closed', ints: [1, 0, 1] }, { name: 'right_closed', ints: [0, 1, 0] },
      { name: 'bin_values', ...tensor([3], [10, 20, 30]) }, { name: 'bin_offsets', ints: [0, 2, 3] },
      { name: 'default_value', f64: -1 }, { name: 'map_missing_to', f64: -9 }, { name: 'output_dtype', s: 'FLOAT64' },
    ], ['ya', 'yb']);
    // 1 is at the open end of both of the first column's intervals.
    expect(vals(o, 'ya')).toEqual([10, -1, 20, -9]);
    expect(vals(o, 'yb')).toEqual([30, 30, -1, -1]);
  });

  test('NormDiscrete', () =>
    expect(vals(run('NormDiscrete', { x: strs([3], ['a', 'b', 'a']) }, [{ name: 'value', s: 'a' }])))
      .toEqual([1, 0, 1]));

  test('MapValues, numbers and labels', () => {
    expect(vals(run('MapValues', { x: f64([3], [1, 2, 7]) }, [
      { name: 'keys', float64s: [1, 2] }, { name: 'values', float64s: [10, 20] }, { name: 'default_value', f64: 0 },
      { name: 'output_dtype', s: 'FLOAT64' }]))).toEqual([10, 20, 0]);
    expect(vals(run('MapValues', { x: f64([2], [0, 1]) }, [
      { name: 'keys', float64s: [0, 1] }, { name: 'values', strings: ['no', 'yes'] }]))).toEqual(['no', 'yes']);
  });

  test('LabelBinarizer: one column for two classes, K columns otherwise', () => {
    expect(vals(run('LabelBinarizer', { x: strs([3], ['n', 'y', 'q']) }, [{ name: 'classes', strings: ['n', 'y'] }])))
      .toEqual([0, 1, 0]);
    const o = run('LabelBinarizer', { x: strs([2], ['b', 'z']) },
                  [{ name: 'classes', strings: ['a', 'b', 'c'] }, { name: 'neg_label', i: -1 }]);
    expect(vals(o)).toEqual([-1, 1, -1, -1, -1, -1]);
  });

  test('MultiLabelBinarizer ignores padding, repeats and unknown labels', () =>
    expect(vals(run('MultiLabelBinarizer', { x: strs([2, 3], ['a', 'a', '', 'x', 'c', 'b']) },
                    [{ name: 'classes', strings: ['a', 'b', 'c'] }]))).toEqual([1, 0, 0, 0, 1, 1]));

  test('MissingIndicator: error_on_new refuses a column missing only now', () => {
    const x = f64([2, 3], [NaN, 1, 2, 3, NaN, 5]);
    expect(vals(run('MissingIndicator', { x }, [{ name: 'feature_indices', ints: [0, 1] }]))).toEqual([1, 0, 0, 1]);
    expect(() => run('MissingIndicator', { x: f64([1, 3], [1, 2, NaN]) }, [{ name: 'feature_indices', ints: [0] }]))
      .toThrow(/error_on_new/);
    expect(vals(run('MissingIndicator', { x: f64([1, 3], [1, 2, NaN]) },
                    [{ name: 'feature_indices', ints: [0] }, { name: 'error_on_new', b: false }]))).toEqual([0]);
  });

  test("Java's Double.toString, which FeatureHasher keys a categorical number with", () => {
    expect([3, 0.001, 1e-4, 1e7, 1234567.5, -2.5, 0, 1.5e-10].map(javaDoubleString))
      .toEqual(['3.0', '0.001', '1.0E-4', '1.0E7', '1234567.5', '-2.5', '0.0', '1.5E-10']);
  });
});

describe('omle.text', () => {
  const x = strs([2], ['  ÜBER\t Straße  ', 'a.b.a']);
  test('Lowercase: full Unicode', () =>
    expect(vals(run('Lowercase', { x }))).toEqual(['  über\t straße  ', 'a.b.a']));
  test('Trim and NormalizeWhitespace: ASCII whitespace only', () => {
    expect(vals(run('Trim', { x }))[0]).toBe('ÜBER\t Straße');
    expect(vals(run('NormalizeWhitespace', { x }))[0]).toBe(' ÜBER  Straße ');
  });
  test('StringReplace: literal, all or first', () => {
    expect(vals(run('StringReplace', { x }, [{ name: 'old', s: '.' }, { name: 'new', s: '$&' }]))[1]).toBe('a$&b$&a');
    expect(vals(run('StringReplace', { x }, [{ name: 'old', s: 'a' }, { name: 'new', s: 'X' }, { name: 'replace_all', b: false }]))[1])
      .toBe('X.b.a');
  });
  test('RegexReplace', () =>
    expect(vals(run('RegexReplace', { x }, [{ name: 'pattern', s: '([ab])\\.' }, { name: 'replacement', s: '<$1>' }]))[1])
      .toBe('<a><b>a'));
  test('AssociationRules: rules in order, each item once, the basket\'s own left out', () => {
    const o = run('AssociationRules', { x: strs([3, 2], ['a', 'b', 'c', '', '', '']) }, [
      { name: 'antecedents', strings: ['a', 'a', 'b', 'c'] }, { name: 'antecedent_offsets', ints: [0, 1, 3, 4] },
      { name: 'consequents', strings: ['b', 'c', 'd', 'c', 'a'] }, { name: 'consequent_offsets', ints: [0, 2, 3, 5] }]);
    expect(o['y']!.shape).toEqual([3, 4]);
    expect(vals(o)).toEqual(['c', 'd', '', '', 'a', '', '', '', '', '', '', '']);
  });
});
