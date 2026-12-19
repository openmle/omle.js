import { describe, expect, test } from 'vitest';
import { compareTensors, Engine } from '../../../src/engine/executor.js';
import type { TensorData } from '../../../src/engine/ops.js';

function numeric(...data: number[]): TensorData {
  return { dtype: 'FLOAT64', shape: [data.length], data: Float64Array.from(data) };
}

describe('verification', () => {
  test('Engine.verify rejects a missing value in place of a prediction', () => {
    const engine = new Engine({
      inputs: [{ name: 'x' }],
      outputs: [{ name: 'x' }],
      tensor_entries: [
        { id: 'in', dense: { name: 'x', float64_data: [1, NaN] } },
        { id: 'out', dense: { name: 'x', float64_data: [1, 2] } },
      ],
      verification: { cases: [{ inputs: [{ id: 'in' }], expected_outputs: [{ id: 'out' }] }] },
    });
    const result = engine.verify();
    expect(result.pass).toBe(false);
    expect(result.cases[0].outputs[0].maxAbsErr).toBe(Infinity);
    expect(result.cases[0].outputs[0].mismatch).toBe('index 1: expected 2, got NaN');
  });

  test('reports the position and values of a missing-value mismatch', () => {
    const result = compareTensors(numeric(1, 0), numeric(1, NaN), 1e-4, 1e-4);
    expect(result.pass).toBe(false);
    expect(result.mismatch).toBe('index 1: expected NaN, got 0');
  });

  test('matches non-finite values only with themselves', () => {
    const values = numeric(NaN, Infinity, -Infinity);
    expect(compareTensors(values, values, 0, 0).pass).toBe(true);
    expect(compareTensors(numeric(0), numeric(Infinity), 1, 1).pass).toBe(false);
    expect(compareTensors(numeric(-Infinity), numeric(Infinity), 1, 1).pass).toBe(false);
  });

  test('compares strings exactly, including missing strings', () => {
    const strings = (v: string | null): TensorData => ({ dtype: 'STRING', shape: [1], data: [v] });
    expect(compareTensors(strings(null), strings(null), 0, 0).pass).toBe(true);
    expect(compareTensors(strings(null), strings(''), 0, 0).pass).toBe(false);
    expect(compareTensors(strings('dog'), strings('cat'), 0, 0).pass).toBe(false);
  });
});
