// Field references (format 0.7): a NameRef with field set reads one named
// column of an [N, D] value, with no TakeSlots node.

import { describe, test, expect } from 'vitest';
import { Engine } from '../../../src/engine/executor.js';
import type { OMLEModel, Node, NodeOutput, TensorType } from '../../../src/ir.js';

const col: TensorType = { dtype: 'FLOAT64', shape: [-1] };

/** Inputs a, b, c; Concat into "m" [N, 3] with columns a_i, b_i, c_i; then readers. */
function threeColumns(readers: Node[], fieldNames = ['a_i', 'b_i', 'c_i']): OMLEModel {
  const m: NodeOutput = { name: 'm', type: { dtype: 'FLOAT64', shape: [-1, 3] }, field_names: fieldNames };
  return {
    inputs: ['a', 'b', 'c'].map(name => ({ name, type: col })),
    outputs: [{ name: 'y' }],
    nodes: [
      { name: 'cat', domain: 'omle.core', op: 'Concat',
        inputs: ['a', 'b', 'c'].map(v => ({ name: { value: v } })), outputs: [m] },
      ...readers,
    ],
  } as OMLEModel;
}

function identity(value: string, field: string, name = 'r'): Node {
  return { name, domain: 'omle.core', op: 'Identity',
           inputs: [{ name: { value, field } }], outputs: [{ name: 'y' }] } as Node;
}

const abc = {
  a: { dtype: 'FLOAT64', shape: [2], data: [1, 2] },
  b: { dtype: 'FLOAT64', shape: [2], data: [10, 20] },
  c: { dtype: 'FLOAT64', shape: [2], data: [100.5, 200.25] },
};

function run(model: OMLEModel, inputs: Record<string, unknown> = abc) {
  return new Engine(model).run(inputs as never);
}

describe('field references', () => {
  test('a node reads one named column of a matrix', () => {
    const out = run(threeColumns([identity('m', 'b_i')]));
    expect(out['y'].shape).toEqual([2]);
    expect(Array.from(out['y'].data as Float64Array)).toEqual([10, 20]);
  });

  test('a Derive expression reads named columns', () => {
    const derive = {
      name: 'd', domain: 'omle.core', op: 'Derive',
      inputs: [{ name: { value: 'm', field: 'c_i' } }, { name: { value: 'm', field: 'b_i' } }],
      outputs: [{ name: 'y' }],
      attributes: [{ name: 'expr', expr: { apply: { function: 'sub', arguments: [
        { ref: { value: 'm', field: 'c_i' } }, { ref: { value: 'm', field: 'b_i' } }] } } }],
    } as Node;
    const out = run(threeColumns([derive]));
    expect(Array.from(out['y'].data as Float64Array)).toEqual([90.5, 180.25]);
  });

  test("a matrix input's features name its columns", () => {
    const model = {
      inputs: [{ name: 'X', type: { dtype: 'FLOAT64', shape: [-1, 2] },
                 features: [{ name: 'age', index: 0 }, { name: 'income', index: 1 }] }],
      outputs: [{ name: 'y' }],
      nodes: [identity('X', 'income')],
    } as OMLEModel;
    const out = run(model, { X: { dtype: 'FLOAT64', shape: [2, 2], data: [1, 0.1, 2, 0.2] } });
    expect(Array.from(out['y'].data as Float64Array)).toEqual([0.1, 0.2]);
  });

  test('a composite inherits the whole value and its nodes read a field', () => {
    const stage = {
      name: 'stage', inputs: [{ name: { value: 'm' } }], outputs: [{ name: 'y' }],
      composite: { input_aliases: [{ from_name: 'm', to_name: 'w' }], nodes: [identity('w', 'c_i')] },
    } as Node;
    const out = run(threeColumns([stage]));
    expect(Array.from(out['y'].data as Float64Array)).toEqual([100.5, 200.25]);
  });

  test("TakeSlots names are its inputs' column names", () => {
    const take = { name: 't', domain: 'omle.core', op: 'TakeSlots', inputs: [{ name: { value: 'm' } }],
                   outputs: [{ name: 'y' }], attributes: [{ name: 'names', strings: ['c_i', 'a_i'] }] } as Node;
    const out = run(threeColumns([take]));
    expect(Array.from(out['y'].data as Float64Array)).toEqual([100.5, 1, 200.25, 2]);
  });

  test('a step records the value a field names a column of, and the model is unchanged', () => {
    const model = threeColumns([identity('m', 'b_i')]);
    const { steps } = new Engine(model).runWithSteps(abc as never);
    expect(Object.keys(steps[1]!.inputs)).toEqual(['m']);
    expect(steps[1]!.inputs['m']!.shape).toEqual([2, 3]);
    expect(model.nodes![1]!.inputs![0]!.name).toEqual({ value: 'm', field: 'b_i' });
  });

  test('refuses fields that do not name one column', () => {
    expect(() => new Engine(threeColumns([identity('m', 'z')]))).toThrow(/no column of that name/);
    expect(() => new Engine(threeColumns([identity('a', 'a')]))).toThrow(/an \[N\] value/);
    expect(() => new Engine(threeColumns([identity('m', 'b_i')], ['a_i', 'b_i', 'b_i'])))
      .toThrow(/given to 2 columns/);
    const stage = { name: 'stage', inputs: [{ name: { value: 'm', field: 'b_i' } }],
                    outputs: [{ name: 'y' }], composite: { nodes: [identity('m', 'b_i')] } } as Node;
    expect(() => new Engine(threeColumns([stage]))).toThrow(/whole values/);
  });
});

describe('validate: field references', () => {
  test('accepts a field naming one column, reports one that does not', async () => {
    const { validate } = await import('../../../src/validate.js');
    const meta = { metadata: { format_version: '0.7.0', name: 't' } };
    const ok = validate({ ...threeColumns([identity('m', 'b_i')]), ...meta } as OMLEModel);
    expect(ok.errors.filter(e => e.message.includes('field'))).toEqual([]);
    const bad = validate({ ...threeColumns([identity('m', 'z')]), ...meta } as OMLEModel);
    expect(bad.errors.some(e => e.message.includes('no column of that name'))).toBe(true);
    const dup = validate({ ...threeColumns([], ['a_i', 'b_i', 'b_i']), ...meta } as OMLEModel);
    expect(dup.warnings.some(w => w.message.includes('8.12'))).toBe(true);
  });
});
