// A null string (StringList.null_indices) is missing, not the empty string:
// it decodes as null, and an encoder matches it only against a null category.

import { describe, test, expect } from 'vitest';
import protobufLight from 'protobufjs/light.js';
import { fromProtoBinary } from '../../src/proto.js';
import { protoDescriptor } from '../../src/proto_descriptor.js';
import { Engine } from '../../src/engine/executor.js';

const root = protobufLight.Root.fromJSON(protoDescriptor);
const ModelType = root.lookupType('omle.OMLEModel');
const encode = (model: object) => ModelType.encode(ModelType.fromObject(model)).finish();

const strings = (values: string[], nulls: number[] = []) =>
  ({ type: { dtype: 'STRING', shape: [values.length] }, string_data: { values, null_indices: nulls } });

/** s → OrdinalEncoder over ["a", null] (unseen 9), OneHotEncoder over the same. */
function model(): Uint8Array {
  const cats = { name: 'categories', tensor: strings(['a', ''], [1]) };
  const offs = { name: 'category_offsets', tensor: { type: { dtype: 'INT64', shape: [2] },
                                                     int64_data: { values: [0, 2] } } };
  return encode({
    metadata: { name: 'nulls', format_version: '0.6.0' },
    inputs: [{ name: 's', type: { dtype: 'STRING', shape: [-1] } }],
    outputs: [{ name: 'code' }, { name: 'onehot' }],
    nodes: [
      { name: 'enc', domain: 'omle.feature', op: 'OrdinalEncoder',
        inputs: [{ name: { value: 's' } }], outputs: [{ name: 'code' }],
        attributes: [cats, offs,
          { name: 'encoded_values', tensor: { type: { dtype: 'FLOAT64', shape: [2] },
                                              float64_data: { values: [0, 1] } } },
          { name: 'default_values', tensor: { type: { dtype: 'FLOAT64', shape: [1] },
                                              float64_data: { values: [9] } } }] },
      { name: 'ohe', domain: 'omle.feature', op: 'OneHotEncoder',
        inputs: [{ name: { value: 's' } }], outputs: [{ name: 'onehot' }],
        attributes: [cats, offs] },
    ],
  });
}

describe('null strings', () => {
  test('null_indices decode as null, beside an ordinary ""', () => {
    const m = fromProtoBinary(model());
    const cats = m.nodes![0]!.attributes!.find(a => a.name === 'categories')!.tensor!;
    expect(cats.string_data).toEqual(['a', null]);
  });

  test('a null matches the null category; "" does not', () => {
    const out = new Engine(fromProtoBinary(model()))
      .run({ s: { dtype: 'STRING', shape: [3], data: ['a', '', null] } } as never);
    expect(Array.from(out['code']!.data as Float64Array)).toEqual([0, 9, 1]);
    expect(Array.from(out['onehot']!.data as Float64Array)).toEqual([1, 0, 0, 0, 0, 1]);
  });
});
