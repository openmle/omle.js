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

  test('Cast: integers truncate toward zero, float32 rounds, either case', () => {
    expect(vals(run('Cast', { x: f64([4], [2.5, -2.5, 1.7, NaN]) }, [{ name: 'output_dtype', s: 'INT64' }])))
      .toEqual([2, -2, 1, NaN]);
    expect(vals(run('Cast', { x: f64([1], [0.1]) }, [{ name: 'output_dtype', s: 'float32' }])))
      .toEqual([Math.fround(0.1)]);
  });

  test('Cast is numeric only', () => {
    expect(() => run('Cast', { x: strs([1], ['1']) }, [{ name: 'output_dtype', s: 'FLOAT64' }])).toThrow(/STRING/);
    expect(() => run('Cast', { x: f64([1], [1]) }, [{ name: 'output_dtype', s: 'STRING' }])).toThrow(/output_dtype/);
  });

  test('Cast: several inputs give one output each, in order', () => {
    const attrs = [{ name: 'output_dtype', s: 'FLOAT32' }];
    const o = run('Cast', { a: f64([2], [0.1, 2]), b: f64([1, 2], [0.2, 0.3]) }, attrs, ['a32', 'b32']);
    expect(vals(o, 'a32')).toEqual([Math.fround(0.1), 2]);
    expect(vals(o, 'b32')).toEqual([Math.fround(0.2), Math.fround(0.3)]);
    expect(o['b32']!.shape).toEqual([1, 2]);
    expect(() => run('Cast', { a: f64([1], [1]), b: f64([1], [2]) }, attrs, ['y']))
      .toThrow(/one output per input/);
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
    ], ['y']);
    // One output, [N, 2]. 1 is at the open end of both of the first column's
    // intervals.
    expect(vals(o, 'y')).toEqual([10, 30, -1, 30, 20, -1, -9, -1]);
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

describe('omle.feature NMF', () => {
  test('nearly parallel components are solved exactly', () => {
    // cond(H H^T) ~ 3e8: coordinate descent from 0 needs ~1e9 sweeps. x = 2 h0
    // + 3 h1 is interior, [2, 3]; x = 3 h1 - 0.5 h0 is on the boundary.
    const d = 1 / 4096;
    const o = run('NMF', { x: f64([2, 3], [5, 5 + 3 * d, 5, 2.5, 2.5 + 3 * d, 2.5]) },
      [{ name: 'components', ...tensor([2, 3], [1, 1, 1, 1, 1 + d, 1]) }]);
    const y = vals(o) as number[];
    expect(y[0]).toBeCloseTo(2, 6);
    expect(y[1]).toBeCloseTo(3, 6);
    expect(y[2]).toBe(0);
    expect(y[3]).toBeCloseTo((2.5 + (1 + d) * (2.5 + 3 * d) + 2.5) / (2 + (1 + d) ** 2), 6);
  });
});

describe('omle.feature KNNImputer', () => {
  // Every training row is at distance 1 from the query in column 1: donors
  // come in row order (scikit-learn's argpartition leaves ties to numpy).
  // Float32 constants make a float32 node, whose output is FLOAT32.
  const train = { tensor: { type: { dtype: 'FLOAT32' as const, shape: [4, 2] },
                            float32_data: [10, 2, 20, 0, 30, 2, 40, 0] } };
  for (const formula of ['direct', 'expanded'])
    for (const k of [1, 2])
      test(`ties by training row, float32 (${formula}, n_neighbors ${k})`, () => {
        const o = run('KNNImputer', { x: f64([1, 2], [NaN, 1]) }, [
          { name: 'train_features', ...train }, { name: 'n_neighbors', i: k },
          { name: 'weights', s: 'distance' }, { name: 'distance_formula', s: formula }]);
        expect(o['y']!.dtype).toBe('FLOAT32');
        expect(vals(o)[0]).toBe(k === 1 ? 10 : 15);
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

describe('omle.ml KNN, as scikit-learn', () => {
  const knn = (attrs: Attribute[], x: In) => vals(run('KNN', { x }, [
    { name: 'train_features', ...tensor([3, 2], [0, 3, 2, 2, 5, 5]) },
    { name: 'train_targets', ...tensor([3, 2], [1, 10, 2, 20, 3, 30]) },
    { name: 'task_type', s: 'regression' }, ...attrs]));
  test('chebyshev, and one output column per target', () =>
    expect(knn([{ name: 'metric', s: 'chebyshev' }, { name: 'n_neighbors', i: 1 }],
               f64([1, 2], [0, 0]))).toEqual([2, 20]));
  test('minkowski p from metric_param_values', () => {
    const p1 = knn([{ name: 'metric', s: 'minkowski' }, { name: 'n_neighbors', i: 1 },
                    { name: 'metric_param_names', strings: ['p'] },
                    { name: 'metric_param_values', ...tensor([1], [1]) }], f64([1, 2], [0, 2.9]));
    // manhattan: |0|+|2.9-3| = 0.1 to the first point
    expect(p1).toEqual([1, 10]);
  });
  test('an exact match takes all the distance weight', () =>
    expect(knn([{ name: 'weights', s: 'distance' }, { name: 'n_neighbors', i: 3 }],
               f64([1, 2], [0, 3]))).toEqual([1, 10]));
  test('an unsupported metric is an error', () =>
    expect(() => knn([{ name: 'metric', s: 'mahalanobis' }], f64([1, 2], [0, 0]))).toThrow(/metric/));
});

describe('omle.feature SplineTransformer extrapolation', () => {
  // degree 1 on knots 0, 1, 2 (augmented -1 .. 3): splines are hats.
  const knots = { name: 'knots', ...tensor([5, 1], [-1, 0, 1, 2, 3]) };
  const spline = (mode: string, x: number[]) => vals(run('SplineTransformer', { x: f64([x.length, 1], x) }, [
    knots, { name: 'degree', i: 1 }, { name: 'extrapolation', s: mode }]));
  test('inside the range', () => expect(spline('constant', [0.5])).toEqual([0.5, 0.5, 0]));
  test('constant: the boundary values of the first degree columns, the rest 0', () =>
    expect(spline('constant', [-5, 7])).toEqual([1, 0, 0, 0, 0, 1]));
  test('linear: continued along the boundary derivative', () =>
    expect(spline('linear', [-1])).toEqual([2, -1, 0]));
  test('error: null outside', () => expect(spline('error', [5]).every(Number.isNaN)).toBe(true));
});

describe('omle.core Derive over a matrix', () => {
  test('evaluated per column, the input standing for each column', () => {
    const expr = { apply: { function: 'omle.functions.mul', arguments: [
      { ref: { value: 'x' } }, { literal: { double_value: 3 } }] } };
    const o = run('Derive', { x: f64([2, 2], [1, 2, 3, 4]) }, [{ name: 'expr', expr } as never]);
    expect(vals(o)).toEqual([3, 6, 9, 12]);
    expect(o['y']!.shape).toEqual([2, 2]);
  });
});

describe('omle.core WeightedSum over several inputs', () => {
  test('element by element, weights as a float list', () =>
    expect(vals(run('WeightedSum', { a: f64([2, 2], [1, 2, 3, 4]), b: f64([2, 2], [10, 20, 30, 40]) },
                    [{ name: 'weights', float64s: [3, -1] }]))).toEqual([-7, -14, -21, -28]));
});

describe('omle.ml KNN feeding the graph', () => {
  test('an INTERMEDIATE output is published', () => {
    const model = {
      inputs: [{ name: 'x' }], outputs: [{ name: 'z' }],
      nodes: [
        { name: 'knn', domain: 'omle.ml', op: 'KNN', inputs: [{ name: { value: 'x' } }],
          outputs: [{ name: 'm', role: 'INTERMEDIATE' }],
          attributes: [{ name: 'train_features', ...tensor([2, 1], [0, 5]) },
                       { name: 'train_targets', ...tensor([2, 1], [1, 2]) },
                       { name: 'task_type', s: 'regression' }, { name: 'n_neighbors', i: 1 }] },
        { name: 'd', domain: 'omle.core', op: 'Derive', inputs: [{ name: { value: 'm' } }],
          outputs: [{ name: 'z' }],
          attributes: [{ name: 'expr', expr: { apply: { function: 'omle.functions.mul', arguments: [
            { ref: { value: 'm' } }, { literal: { double_value: 10 } }] } } }] },
      ],
    } as unknown as OMLEModel;
    const out = new Engine(model).run({ x: { dtype: 'FLOAT64', shape: [1, 1], data: new Float64Array([4]) } } as never);
    expect(Array.from(out['z']!.data as ArrayLike<number>)).toEqual([20]);
  });
});

describe('omle.core SoftVote weights', () => {
  const p1 = f64([1, 2], [0.2, 0.8]), p2 = f64([1, 2], [0.6, 0.4]);
  test('the weighted average of the probabilities', () =>
    expect(vals(run('SoftVote', { p1, p2 }, [{ name: 'weights', float64s: [3, 1] }]))
      .map(v => Number((v as number).toFixed(12)))).toEqual([0.3, 0.7]));
  test('no weights: the plain average', () =>
    expect(vals(run('SoftVote', { p1, p2 })).map(v => Number((v as number).toFixed(12)))).toEqual([0.4, 0.6]));
});

describe('omle.feature TargetEncoder', () => {
  const tables = (kind: string, enc: number[], encShape: number[], def: number[], defShape: number[]) => [
    { name: 'categories', tensor: { type: { dtype: 'STRING' as const, shape: [2] }, string_data: ['1', '2'] } },
    { name: 'category_offsets', tensor: { type: { dtype: 'INT64' as const, shape: [2] }, int64_data: [0, 2] } },
    { name: 'encoded_values', ...tensor(encShape, enc) },
    { name: 'default_values', ...tensor(defShape, def) },
    { name: 'target_kind', s: kind },
  ] as Attribute[];
  test('one value per category', () =>
    expect(vals(run('TargetEncoder', { x: f64([3, 1], [1, 2, 9]) },
                    tables('regression', [0.5, 1.5], [2], [7], [1])))).toEqual([0.5, 1.5, 7]));
  test('multiclass: K values per category, the defaults for an unseen one', () =>
    expect(vals(run('TargetEncoder', { x: f64([2, 1], [2, 9]) },
                    tables('multiclass', [.1, .2, .7, .5, .3, .2], [2, 3], [.4, .4, .2], [1, 3]))))
      .toEqual([.5, .3, .2, .4, .4, .2]));
});

describe('omle.feature Imputer', () => {
  test('a scalar fill_value', () =>
    expect(vals(run('Imputer', { x: f64([2, 2], [NaN, 1, 2, NaN]) }, [{ name: 'fill_value', f64: Infinity }])))
      .toEqual([Infinity, 1, 2, Infinity]));
});

describe('omle.feature NormContinuous', () => {
  // Breakpoints (0, 0) (1, 2) (3, 4): slopes 2 then 1. The end breakpoints are
  // inside the range; only -1 and 5 are outliers.
  const x = [-1, 0, 0.5, 1, 3, 5, NaN];
  const norm = (extra: Attribute[]) => vals(run('NormContinuous', { x: f64([7, 1], x) }, [
    { name: 'orig_points', ...tensor([3], [0, 1, 3]) },
    { name: 'norm_points', ...tensor([3], [0, 2, 4]) },
    { name: 'point_offsets', ...tensor([2], [0, 3]) }, ...extra]));
  test('as_is, the default, extends the end segments', () => {
    expect(norm([])).toEqual([-2, 0, 1, 2, 4, 6, NaN]);
    expect(norm([{ name: 'outlier_treatment', s: 'as_is' }])).toEqual([-2, 0, 1, 2, 4, 6, NaN]);
  });
  test('as_extreme_values clamps', () =>
    expect(norm([{ name: 'outlier_treatment', s: 'as_extreme_values' }])).toEqual([0, 0, 1, 2, 4, 4, NaN]));
  test('as_missing_values', () =>
    expect(norm([{ name: 'outlier_treatment', s: 'as_missing_values' }])).toEqual([NaN, 0, 1, 2, 4, NaN, NaN]));
  test('map_missing_to stands in for outliers and missing inputs', () =>
    expect(norm([{ name: 'outlier_treatment', s: 'as_missing_values' }, { name: 'map_missing_to', f64: 9 }]))
      .toEqual([9, 0, 1, 2, 4, 9, 9]));
});

describe('tensor entries', () => {
  const knn = (entries: unknown[], featuresRef: string) => {
    const model = {
      inputs: [{ name: 'x' }], outputs: [{ name: 'y' }], tensor_entries: entries,
      nodes: [{ name: 'knn', domain: 'omle.ml', op: 'KNN', inputs: [{ name: { value: 'x' } }],
                outputs: [{ name: 'y' }],
                attributes: [{ name: 'train_features', tensor_ref: { id: featuresRef } },
                             { name: 'train_targets', ...tensor([3, 1], [10, 20, 30]) },
                             { name: 'task_type', s: 'regression' }, { name: 'n_neighbors', i: 1 }] }],
    } as unknown as OMLEModel;
    return Array.from(new Engine(model).run(
      { x: { dtype: 'FLOAT64', shape: [1, 2], data: new Float64Array([0, 3.1]) } } as never)['y']!.data as ArrayLike<number>);
  };
  test('a sparse (CSR) constant, densified', () =>
    // rows (0, 0), (0, 3), (5, 0): the nearest to (0, 3.1) is the second
    expect(knn([{ id: 'pts', sparse: { type: { dtype: 'FLOAT64', shape: [3, 2] },
                                       csr: { indices: [1, 0], indptr: [0, 0, 1, 2], float64_data: [3, 5] } } }],
               'pts')).toEqual([20]));
  test('encoder tables by reference', () => {
    const model = {
      inputs: [{ name: 'c' }], outputs: [{ name: 'y' }],
      tensor_entries: [
        { id: 'cats', dense: { type: { dtype: 'STRING', shape: [2] }, string_data: ['a', 'b'] } },
        { id: 'vals', dense: { type: { dtype: 'FLOAT64', shape: [2] }, float64_data: [0.25, 0.75] } }],
      nodes: [{ name: 'enc', domain: 'omle.feature', op: 'OrdinalEncoder', inputs: [{ name: { value: 'c' } }],
                outputs: [{ name: 'y' }],
                attributes: [{ name: 'categories', tensor_ref: { id: 'cats' } },
                             { name: 'encoded_values', tensor_ref: { id: 'vals' } }] }],
    } as unknown as OMLEModel;
    const out = new Engine(model).run({ c: { dtype: 'STRING', shape: [2], data: ['b', 'a'] } } as never);
    expect(Array.from(out['y']!.data as ArrayLike<number>)).toEqual([0.75, 0.25]);
  });
  // Two columns, unseen labels taking default_values (Spark's StringIndexer
  // under handleInvalid='keep'), written as one output per input or as one.
  const ordinalTwoColumns = (outputs: string[]) => {
    const model = {
      inputs: [{ name: 's' }, { name: 't' }], outputs: outputs.map(name => ({ name })),
      tensor_entries: [
        { id: 'cats', dense: { type: { dtype: 'STRING', shape: [5] }, string_data: ['a', 'b', 'x', 'y', 'z'] } },
        { id: 'offs', dense: { type: { dtype: 'INT64', shape: [3] }, int64_data: [0, 2, 5] } },
        { id: 'vals', dense: { type: { dtype: 'FLOAT64', shape: [5] }, float64_data: [0, 1, 0, 1, 2] } },
        { id: 'unseen', dense: { type: { dtype: 'FLOAT64', shape: [2] }, float64_data: [2, 3] } }],
      nodes: [{ name: 'enc', domain: 'omle.feature', op: 'OrdinalEncoder',
                inputs: [{ name: { value: 's' } }, { name: { value: 't' } }],
                outputs: outputs.map(name => ({ name })),
                attributes: [{ name: 'categories', tensor_ref: { id: 'cats' } },
                             { name: 'category_offsets', tensor_ref: { id: 'offs' } },
                             { name: 'encoded_values', tensor_ref: { id: 'vals' } },
                             { name: 'default_values', tensor_ref: { id: 'unseen' } }] }],
    } as unknown as OMLEModel;
    return new Engine(model).run({ s: strs([3], ['b', 'a', 'q']), t: strs([3], ['z', 'q', 'x']) } as never);
  };
  test('OrdinalEncoder: every input in one output', () => {
    const out = ordinalTwoColumns(['y']);
    expect(out['y']!.shape).toEqual([3, 2]);
    expect(Array.from(out['y']!.data as ArrayLike<number>)).toEqual([1, 2, 0, 3, 2, 0]);
  });

  // Several inputs give one output holding their logical columns in order: one
  // per [N] input, every column of an [N, D] input. A null matches no category.
  const columnBesideMatrix = (op: string) => {
    const cats = op === 'LabelEncoder' ? 'labels' : 'categories';
    const offs = op === 'LabelEncoder' ? 'label_offsets' : 'category_offsets';
    const model = {
      inputs: [{ name: 's' }, { name: 'm' }], outputs: [{ name: 'y' }],
      nodes: [{ name: 'enc', domain: 'omle.feature', op,
                inputs: [{ name: { value: 's' } }, { name: { value: 'm' } }],
                outputs: [{ name: 'y' }],
                attributes: [
                  { name: cats, tensor: { type: { dtype: 'STRING', shape: [6] },
                                          string_data: ['a', 'b', 'x', 'y', 'p', 'q'] } },
                  { name: offs, tensor: { type: { dtype: 'INT64', shape: [4] }, int64_data: [0, 2, 4, 6] } }] }],
    } as unknown as OMLEModel;
    return new Engine(model).run({
      s: { dtype: 'STRING', shape: [2], data: ['b', null] },
      m: { dtype: 'STRING', shape: [2, 2], data: ['y', 'p', 'x', 'q'] },
    } as never)['y']!;
  };
  test.each(['OrdinalEncoder', 'LabelEncoder'])('%s: a column beside a matrix, one output', op => {
    const y = columnBesideMatrix(op);
    expect(y.shape).toEqual([2, 3]);
    expect(Array.from(y.data as ArrayLike<number>)).toEqual([1, 1, 0, NaN, 0, 1]);
  });
  test('OneHotEncoder: a column beside a matrix, one output', () => {
    const y = columnBesideMatrix('OneHotEncoder');
    expect(y.shape).toEqual([2, 6]);
    expect(Array.from(y.data as ArrayLike<number>)).toEqual([0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1]);
  });
});

// A null string: kept by the operators that pass, rearrange or map strings, no
// tokens for a tokenizer, a missing input for NormDiscrete and MapValues.
describe('null strings', () => {
  const s = (): In => ({ dtype: 'STRING', shape: [3], data: ['Ab', null, ''] });
  test.each([
    ['Lowercase', [], ['ab', null, '']],
    ['Trim', [], ['Ab', null, '']],
    ['NormalizeWhitespace', [], ['Ab', null, '']],
    ['StringReplace', [{ name: 'old', s: 'A' }, { name: 'new', s: 'X' }], ['Xb', null, '']],
    ['RegexReplace', [{ name: 'pattern', s: 'A' }, { name: 'replacement', s: 'X' }], ['Xb', null, '']],
  ] as [string, Attribute[], unknown[]][])('%s keeps a null', (op, attrs, want) => {
    expect(vals(run(op, { s: s() }, attrs))).toEqual(want);
  });

  test.each(['Tokenizer', 'RegexTokenizer'])('%s: a null gives no tokens', op => {
    const attrs = op === 'RegexTokenizer' ? [{ name: 'pattern', s: '\\s+' }] : [];
    const y = run(op, { s: { dtype: 'STRING', shape: [2], data: ['a b', null] } }, attrs as Attribute[]);
    expect(vals(y)).toEqual(['a', 'b', '', '']);
  });

  test('Concat, TakeSlots and Split carry strings and nulls', () => {
    const t: In = { dtype: 'STRING', shape: [3, 2], data: ['p', 'q', 'r', null, '', 'u'] };
    const c = run('Concat', { s: s(), t });
    expect(c['y']!.shape).toEqual([3, 3]);
    expect(vals(c)).toEqual(['Ab', 'p', 'q', null, 'r', null, '', '', 'u']);
    expect(vals(run('TakeSlots', { s: s(), t }, [{ name: 'indices', ints: [2, 0] }])))
      .toEqual(['q', 'Ab', null, null, 'u', '']);
    const o = run('Split', { t }, [{ name: 'sections', ints: [1, 1] }], ['a', 'b']);
    expect(vals(o, 'b')).toEqual(['q', null, 'u']);
  });

  test('NormDiscrete and MapValues read a null as missing', () => {
    expect(vals(run('NormDiscrete', { s: s() }, [{ name: 'value', s: 'Ab' }, { name: 'map_missing_to', f64: 7 }])))
      .toEqual([1, 7, 0]);
    const keys = { tensor: { type: { dtype: 'STRING' as const, shape: [2] }, string_data: ['Ab', ''] } };
    expect(vals(run('MapValues', { s: s() }, [{ name: 'keys', ...keys }, { name: 'values', ...tensor([2], [1, 2]) },
      { name: 'default_value', f64: -1 }, { name: 'output_dtype', s: 'FLOAT64' }]))).toEqual([1, NaN, 2]);
  });
});

describe('MapValues with string values', () => {
  test('no match and no default_value give null, not ""', () => {
    const labels = { tensor: { type: { dtype: 'STRING' as const, shape: [2] }, string_data: ['cat', 'dog'] } };
    expect(vals(run('MapValues', { i: f64([3], [1, 7, NaN]) }, [{ name: 'keys', ...tensor([2], [0, 1]) },
      { name: 'values', ...labels }, { name: 'map_missing_to', s: '?' }]))).toEqual(['dog', null, '?']);
  });
});

describe('NGram and Normalizer', () => {
  test('NGram: n_min defaults to 1', () => {
    expect(vals(run('NGram', { s: { dtype: 'STRING', shape: [1, 2], data: ['a', 'b'] } }, [{ name: 'n_max', i: 2 }])))
      .toEqual(['a', 'b', 'a b']);
  });
  test('Normalizer: a NaN makes the row NaN; p and zero_threshold', () => {
    expect(vals(run('Normalizer', { x: f64([1, 2], [NaN, 3]) }, [{ name: 'norm', s: 'max' }]))).toEqual([NaN, NaN]);
    expect(vals(run('Normalizer', { x: f64([1, 2], [3, 4]) }, [{ name: 'p', f64: 2 }]))).toEqual([0.6, 0.8]);
    expect(vals(run('Normalizer', { x: f64([1, 2], [0.3, 0.4]) }, [{ name: 'zero_threshold', f64: 1 }])))
      .toEqual([0.3, 0.4]);
  });
});

describe('omle.core SAMMEVote classes', () => {
  // SAMMEVote names its outputs by role, so this builds the node itself.
  function samme(inputs: Record<string, In>, attributes: Attribute[]) {
    const model = {
      inputs: Object.keys(inputs).map(name => ({ name })),
      outputs: [{ name: 'p' }, { name: 'y' }],
      nodes: [{ name: 'n', domain: 'omle.core', op: 'SAMMEVote', attributes,
                inputs: Object.keys(inputs).map(name => ({ name: { value: name } })),
                outputs: [{ name: 'p', role: 'PROBABILITY' }, { name: 'y', role: 'PREDICTION' }] }],
    } as unknown as OMLEModel;
    const feed = Object.fromEntries(Object.entries(inputs).map(([k, v]) =>
      [k, { ...v, data: new Float64Array(v.data as number[]) }]));
    return new Engine(model).run(feed as never);
  }

  test('votes count at a label\'s position in classes, and the prediction is the label', () => {
    // n_classes = 3 is ignored: classes gives K = 2.
    const o = samme({ v0: f64([1], [7]), v1: f64([1], [3]) },
      [{ name: 'weights', float64s: [3, 1] }, { name: 'classes', ...tensor([2], [3, 7]) },
       { name: 'n_classes', i: 3 } as unknown as Attribute]);
    // decision: label 7 gets 3/4 - 1/4 = 0.5, label 3 gets -0.5.
    const p7 = 1 / (1 + Math.exp(-1));
    const p = vals(o, 'p') as number[];
    expect(p.length).toBe(2);
    expect(p[0]).toBeCloseTo(1 - p7, 12);
    expect(p[1]).toBeCloseTo(p7, 12);
    expect(vals(o, 'y')).toEqual([7]);
  });

  test('outputs are placed by role, and without one in the registry\'s order', () => {
    const ins = { v0: f64([1], [1]), v1: f64([1], [1]) };
    const attributes = [{ name: 'weights', float64s: [1, 1] }, { name: 'classes', ...tensor([2], [0, 1]) }];
    const model = (outputs: object[]) => ({
      inputs: [{ name: 'v0' }, { name: 'v1' }],
      outputs: [{ name: 'a' }, { name: 'b' }],
      nodes: [{ name: 'n', domain: 'omle.core', op: 'SAMMEVote', attributes,
                inputs: [{ name: { value: 'v0' } }, { name: { value: 'v1' } }], outputs }],
    }) as unknown as OMLEModel;
    const feed = Object.fromEntries(Object.entries(ins).map(([k, v]) =>
      [k, { ...v, data: new Float64Array(v.data as number[]) }]));
    // Probability first, as converters before 0.6.1 wrote it: roles decide.
    const old = new Engine(model([{ name: 'a', role: 'PROBABILITY' }, { name: 'b', role: 'PREDICTION' }]))
      .run(feed as never);
    expect(old.a!.shape).toEqual([1, 2]);
    expect(Array.from(old.b!.data as ArrayLike<number>)).toEqual([1]);
    // No roles: prediction, then probability.
    const bare = new Engine(model([{ name: 'a' }, { name: 'b' }])).run(feed as never);
    expect(Array.from(bare.a!.data as ArrayLike<number>)).toEqual([1]);
    expect(bare.b!.shape).toEqual([1, 2]);
  });

  test('classes [0, 1, 2] gives what n_classes = 3 gives', () => {
    const ins = { v0: f64([3], [0, 2, 1]), v1: f64([3], [2, 2, 1]) };
    const w = { name: 'weights', float64s: [2, 1] };
    const a = samme(ins, [w, { name: 'n_classes', i: 3 } as unknown as Attribute]);
    const b = samme(ins, [w, { name: 'classes', ...tensor([3], [0, 1, 2]) }]);
    expect(vals(b, 'p')).toEqual(vals(a, 'p'));
    expect(vals(b, 'y')).toEqual(vals(a, 'y'));
    expect(vals(b, 'y')).toEqual([0, 2, 1]);
  });
});

describe('omle.ml Linear without probabilities', () => {
  // RidgeClassifier, a Perceptron: no post-transform, a SCORE second output.
  function linear(coef: number[], shape: number[], task: string, x: number[], xShape: number[]) {
    const model = {
      inputs: [{ name: 'x' }],
      outputs: [{ name: 'y' }, { name: 'd' }],
      nodes: [{ name: 'n', domain: 'omle.ml', op: 'Linear', inputs: [{ name: { value: 'x' } }],
                outputs: [{ name: 'y', role: 'PREDICTION' }, { name: 'd', role: 'SCORE' }],
                linear: { task_type: task, coefficients: tensor(shape, coef) } }],
    } as unknown as OMLEModel;
    return new Engine(model).run({ x: { dtype: 'FLOAT64', shape: xShape, data: new Float64Array(x) } } as never);
  }

  test('binary: the label is d > 0 and the score is d', () => {
    // d = 0.3 would be class 0 read as a probability (p > 0.5).
    const o = linear([1], [1], 'BINARY', [0.3, -0.2, 0], [3, 1]);
    expect(vals(o, 'y')).toEqual([1, 0, 0]);
    expect(vals(o, 'd')).toEqual([0.3, -0.2, 0]);
  });

  test('multiclass: the label is the largest decision value, a tie to the smaller class', () => {
    // W = [[1,0],[0,1],[1,1]]: [2, 1] → [2, 1, 3]; [0, 5] → [0, 5, 5].
    const o = linear([1, 0, 0, 1, 1, 1], [3, 2], 'MULTICLASS', [2, 1, 0, 5], [2, 2]);
    expect(vals(o, 'y')).toEqual([2, 1]);
    expect(vals(o, 'd')).toEqual([2, 1, 3, 0, 5, 5]);
  });
});

describe('omle.ml Linear with MODIFIED_HUBER', () => {
  test('the label is the largest decision value, not the largest probability', () => {
    // Decision values [1.5, 3, 0] give probabilities [0.4, 0.4, 0.2].
    const model = {
      inputs: [{ name: 'x' }],
      outputs: [{ name: 'y' }, { name: 'p' }],
      nodes: [{ name: 'n', domain: 'omle.ml', op: 'Linear', inputs: [{ name: { value: 'x' } }],
                outputs: [{ name: 'y', role: 'PREDICTION' }, { name: 'p', role: 'PROBABILITY' }],
                linear: { task_type: 'MULTICLASS', post_transform: 'MODIFIED_HUBER',
                          coefficients: tensor([3, 1], [1.5, 3, 0]) } }],
    } as unknown as OMLEModel;
    const o = new Engine(model).run({ x: { dtype: 'FLOAT64', shape: [1, 1], data: new Float64Array([1]) } } as never);
    (vals(o, 'p') as number[]).forEach((v, i) => expect(v).toBeCloseTo([0.4, 0.4, 0.2][i], 14));
    expect(vals(o, 'y')).toEqual([1]);
  });
});

// Format 0.6.2: each floating-point constant sets the precision of the
// arithmetic it takes part in; the values it meets are widened or narrowed.
describe('constants set the precision', () => {
  const t32 = (data: number[]) => ({ tensor: { type: { dtype: 'FLOAT32' as const, shape: [data.length] }, float32_data: data } });
  const t64 = (data: number[]) => ({ tensor: { type: { dtype: 'FLOAT64' as const, shape: [data.length] }, float64_data: data } });
  const scale = (mean: ReturnType<typeof t32> | ReturnType<typeof t64>) => {
    const model = {
      inputs: [{ name: 'x' }], outputs: [{ name: 'y' }],
      nodes: [{ name: 'n', domain: 'omle.feature', op: 'StandardScaler',
                attributes: [{ name: 'mean', ...mean }],
                inputs: [{ name: { value: 'x' } }], outputs: [{ name: 'y' }] }],
    } as unknown as OMLEModel;
    return new Engine(model).run({ x: { dtype: 'FLOAT64', shape: [1], data: new Float64Array([0.1]) } } as never)['y']!;
  };

  test('FLOAT32 constants narrow float64 data and give a float32 result', () => {
    const y = scale(t32([0]));
    expect(y.dtype).toBe('FLOAT32');
    expect(Array.from(y.data as ArrayLike<number>)).toEqual([Math.fround(0.1)]);
  });

  test('FLOAT64 constants keep float64', () => {
    const y = scale(t64([0]));
    expect(y.dtype).toBe('FLOAT64');
    expect(Array.from(y.data as ArrayLike<number>)).toEqual([0.1]);
  });

  test('a FLOAT32 literal narrows the comparison it takes part in', () => {
    const lessThan = (literal: Record<string, number>) => {
      const model = {
        inputs: [{ name: 'x' }], outputs: [{ name: 'y' }],
        nodes: [{ name: 'n', domain: 'omle.core', op: 'Derive',
                  attributes: [{ name: 'expr', expr: { apply: { function: 'less_than', arguments: [
                    { ref: { value: 'x' } }, { literal } ] } } }],
                  inputs: [{ name: { value: 'x' } }], outputs: [{ name: 'y' }] }],
      } as unknown as OMLEModel;
      const out = new Engine(model).run({ x: { dtype: 'FLOAT64', shape: [1], data: new Float64Array([0.1]) } } as never);
      return Array.from(out['y']!.data as ArrayLike<number>)[0];
    };
    // 0.1 < float32(0.1) in float64, but not once 0.1 is rounded to float32.
    expect(lessThan({ double_value: Math.fround(0.1) })).toBe(1);
    expect(lessThan({ float_value: Math.fround(0.1) })).toBe(0);
  });
});
