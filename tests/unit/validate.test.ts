// Unit tests for src/validate.ts — metadata.format_version handling.
//
// The rule matches omle/_format.py: the same MAJOR as FORMAT_VERSION and a MINOR
// no newer, back to OLDEST_FORMAT_VERSION (an older one keeps its meaning), is
// valid; a newer MINOR is a warning, and only for a model with no verification
// cases; an older MINOR than that, or another MAJOR, is an error. FORMAT_VERSION is generated from omle.proto's header, and
// every version below is computed from it, so a format bump needs no edit here.

import { readFileSync, existsSync, readdirSync } from 'node:fs';
import { describe, test, expect } from 'vitest';
import { validate, isReadableFormat, isSupportedFormat, parseFormatVersion, OLDEST_FORMAT_VERSION } from '../../src/validate.js';
import { FORMAT_VERSION } from '../../src/proto_descriptor.js';
import { OPERATOR_NAMESPACES, FUNCTION_NAMESPACES } from '../../src/registry_names.js';
import type { OMLEModel, Node, NodeOutput } from '../../src/ir.js';

const [MAJOR, MINOR] = parseFormatVersion(FORMAT_VERSION)!;
const NEWER_MINOR = `${MAJOR}.${MINOR + 1}.0`;
const NEWER_MAJOR = `${MAJOR + 1}.0.0`;
const OLDEST_MINOR = parseFormatVersion(OLDEST_FORMAT_VERSION)![1];

function issuesFor(format_version?: string, verification?: OMLEModel['verification']) {
  const model = { metadata: { name: 'm', format_version }, verification } as OMLEModel;
  const result = validate(model);
  const at = (s: 'error' | 'warning') =>
    (s === 'error' ? result.errors : result.warnings)
      .filter(i => i.path === 'metadata.format_version');
  return { result, errors: at('error'), warnings: at('warning') };
}

describe('FORMAT_VERSION', () => {
  test('is MAJOR.MINOR.PATCH', () => {
    expect(FORMAT_VERSION).toMatch(/^\d+\.\d+\.\d+$/);
  });

  test("is the one omle.proto states, when omle is checked out alongside", () => {
    const proto = new URL('../../../omle/protobuf/omle.proto', import.meta.url);
    if (!existsSync(proto)) return;
    const stated = [...readFileSync(proto, 'utf8').matchAll(/^\/\/ Format version: (\S+)$/gm)]
      .map(m => m[1]);
    expect(stated).toEqual([FORMAT_VERSION]);
  });
});

describe('format_version', () => {
  test('the current version, a later patch and MAJOR.MINOR are valid', () => {
    for (const v of [FORMAT_VERSION, `${MAJOR}.${MINOR}.9`, `${MAJOR}.${MINOR}`]) {
      const { result, errors, warnings } = issuesFor(v);
      expect(errors).toEqual([]);
      expect(warnings).toEqual([]);
      expect(result.valid).toBe(true);
    }
  });

  test('an older MINOR back to the oldest readable one is valid, without a warning', () => {
    for (let m = OLDEST_MINOR; m < MINOR; m++) {
      for (const v of [`${MAJOR}.${m}.0`, `${MAJOR}.${m}.3`]) {
        expect(isSupportedFormat(v)).toBe(true);
        const { result, errors, warnings } = issuesFor(v);
        expect(errors).toEqual([]);
        expect(warnings).toEqual([]);
        expect(result.valid).toBe(true);
      }
    }
  });

  test('a newer MINOR is a warning, not an error', () => {
    expect(isReadableFormat(NEWER_MINOR)).toBe(true);
    expect(isSupportedFormat(NEWER_MINOR)).toBe(false);
    const { result, errors, warnings } = issuesFor(NEWER_MINOR);
    expect(errors).toEqual([]);
    expect(warnings).toHaveLength(1);
    expect(warnings[0]?.message).toContain(NEWER_MINOR);
    expect(result.valid).toBe(true);
  });

  test('verification cases settle a newer MINOR', () => {
    const verification = { cases: [{ inputs: [], expected_outputs: [] }] } as unknown as OMLEModel['verification'];
    const { errors, warnings } = issuesFor(NEWER_MINOR, verification);
    expect(errors).toEqual([]);
    expect(warnings).toEqual([]);
  });

  test('an older MINOR than the oldest readable one, or another MAJOR, is an error', () => {
    const older = Array.from({ length: OLDEST_MINOR }, (_, m) => `${MAJOR}.${m}.0`);
    const verification = { cases: [{ inputs: [], expected_outputs: [] }] } as unknown as OMLEModel['verification'];
    for (const v of [...older, NEWER_MAJOR]) {
      expect(isReadableFormat(v)).toBe(false);
      const { result, errors } = issuesFor(v);
      expect(errors).toHaveLength(1);
      expect(errors[0]?.message).toContain(v);
      expect(errors[0]?.message).toContain(FORMAT_VERSION);
      expect(result.valid).toBe(false);
      // Its verification cases were decoded against the wrong field numbers too.
      expect(issuesFor(v, verification).errors).toHaveLength(1);
    }
  });

  test('a malformed version is an error', () => {
    for (const v of ['not-a-version', '0.1.x', '0..1', '0.1.2.3']) {
      const { errors } = issuesFor(v);
      expect(errors).toHaveLength(1);
      expect(errors[0]?.message).toContain('Malformed');
    }
  });

  test('a missing version is an error, matching the Python SDK', () => {
    const { result, errors } = issuesFor(undefined);
    expect(errors).toHaveLength(1);
    expect(errors[0]?.message).toContain('must not be empty');
    expect(result.valid).toBe(false);
  });
});

// Rule 2.2, as omle/validation.py: a node in a standard operator namespace, and
// a function call in a standard function namespace, need that namespace imported.
describe('imports', () => {
  test("the registry names are omle's, when omle is checked out alongside", () => {
    const root = new URL('../../../omle/registries/', import.meta.url);
    if (!existsSync(root)) return;
    const read = (kind: string, key: string) => {
      const dir = new URL(`${kind}/namespaces/`, root);
      return Object.fromEntries(readdirSync(dir).filter(f => f.endsWith('.json')).map(f => {
        const ns = JSON.parse(readFileSync(new URL(f, dir), 'utf8')) as Record<string, unknown>;
        const names = (ns[key] as { name: string }[]).map(e => e.name).sort();
        return [ns['name'] as string, names];
      }));
    };
    // If this fails, run `npm run gen:registry:local`.
    expect(OPERATOR_NAMESPACES).toEqual(read('operators', 'operators'));
    expect(FUNCTION_NAMESPACES).toEqual(read('functions', 'functions'));
  });

  const metadata = { name: 'm', format_version: FORMAT_VERSION };
  const fns = [{ namespace: 'omle.functions', version: '0.2' }];
  const call = (fn: string): Node => ({
    name: 'd', domain: 'omle.core', op: 'Derive',
    inputs: [{ name: { value: 'x' } }], outputs: [{ name: 'y' }],
    attributes: [{ name: 'expr', expr: { apply: { function: fn, arguments: [{ ref: { value: 'x' } }] } } }],
  });
  const model = (nodes: Node[], extra: Partial<OMLEModel> = {}): OMLEModel => ({
    metadata,
    operator_imports: [{ namespace: 'omle.core', version: '0.3' }],
    inputs: [{ name: 'x', type: { dtype: 'FLOAT64', shape: [-1] } }],
    nodes,
    ...extra,
  } as OMLEModel);
  const errors = (m: OMLEModel) => validate(m).errors.map(e => e.message);

  test('a node needs its operator namespace imported, inside a composite too', () => {
    const inner = model([call('abs')], { function_imports: fns }).nodes!;
    const composite: Node = {
      name: 'c', domain: 'omle.core', op: 'Composite',
      inputs: [{ name: { value: 'x' } }], outputs: [{ name: 'z' }],
      composite: { nodes: inner },
    };
    const m = model([composite], { function_imports: fns, operator_imports: [] });
    expect(errors(m)).toEqual([
      'Node "c" uses namespace "omle.core" which is not declared in operator_imports',
      'Node "d" uses namespace "omle.core" which is not declared in operator_imports',
    ]);
    expect(validate(model([composite], { function_imports: fns })).valid).toBe(true);
  });

  test('an operator its namespace does not define is an error', () => {
    const m = model([{ ...call('abs'), op: 'Nope' }], { function_imports: fns });
    expect(validate(m).errors.map(e => [e.path, e.message])).toEqual([
      ['nodes[0].op', 'Unknown operator "Nope" in namespace "omle.core"'],
    ]);
    expect(validate(model([{ ...call('abs'), domain: 'com.example', op: 'Nope' }],
      { function_imports: fns })).valid).toBe(true);
  });

  test('Cast has one output per input', () => {
    const cast = (outs: string[]): Node => ({
      name: 'c', domain: 'omle.core', op: 'Cast',
      inputs: [{ name: { value: 'x' } }, { name: { value: 'x' } }],
      outputs: outs.map(name => ({ name })),
      attributes: [{ name: 'output_dtype', s: 'FLOAT64' }],
    });
    expect(validate(model([cast(['a', 'b'])])).valid).toBe(true);
    expect(validate(model([cast(['a'])])).errors.map(e => e.message)).toEqual([
      'Cast: one output per input; the node has 2 inputs and 1 output',
    ]);
  });

  test('an unknown operator inside a composite is an error', () => {
    const composite: Node = {
      name: 'c', domain: 'omle.core', op: 'Composite',
      inputs: [{ name: { value: 'x' } }], outputs: [{ name: 'z' }],
      composite: { nodes: [{ ...call('abs'), op: 'Nope' }] },
    };
    expect(validate(model([composite], { function_imports: fns })).errors.map(e => [e.path, e.message]))
      .toEqual([['nodes[0].composite.nodes[0].op', 'Unknown operator "Nope" in namespace "omle.core"']]);
  });

  test('a vendor operator namespace needs no import', () => {
    expect(validate(model([{ ...call('abs'), domain: 'com.example' }], { function_imports: fns })).valid)
      .toBe(true);
  });

  test('a function call needs its namespace imported, qualified or not', () => {
    for (const fn of ['abs', 'omle.functions.abs']) {
      expect(validate(model([call(fn)], { function_imports: fns })).valid).toBe(true);
    }
    expect(errors(model([call('omle.functions.abs')]))).toEqual([
      'Function "omle.functions.abs" is in namespace "omle.functions", which is not declared in function_imports',
    ]);
    expect(errors(model([call('abs')]))[0]).toContain('does not resolve');
  });

  test('a function the namespace does not define is an error', () => {
    expect(errors(model([call('omle.functions.nope')], { function_imports: fns }))).toEqual([
      'Function "omle.functions.nope" is not defined in "omle.functions"',
    ]);
    expect(errors(model([call('nope')], { function_imports: fns }))[0]).toContain('does not resolve');
  });

  test("the model's own functions and vendor functions need no import", () => {
    const own = { name: 'twice', parameters: [{ name: 'v' }], body: { ref: { value: 'v' } } };
    expect(validate(model([call('twice')], { functions: [own] } as Partial<OMLEModel>)).valid).toBe(true);
    expect(validate(model([call('com.example.f')])).valid).toBe(true);
  });

  test('calls nested in arguments and in function bodies are checked', () => {
    const nested = call('abs');
    nested.attributes![0]!.expr!.apply!.arguments = [{ apply: { function: 'omle.functions.exp', arguments: [] } }];
    expect(errors(model([nested], { function_imports: [] }))).toHaveLength(2);
    const fn = { name: 'f', parameters: [], body: { apply: { function: 'exp', arguments: [] } } };
    expect(validate(model([], { functions: [fn] } as Partial<OMLEModel>)).errors.map(e => e.path))
      .toEqual(['functions[0]("f").body']);
  });
});

describe('Linear task types (rules 16.0.1, 16.3.5-16.3.7)', () => {
  function linear(linearBody: Record<string, unknown>, outputs: Node['outputs'] = [{ name: 'y' }],
    format_version = FORMAT_VERSION): OMLEModel {
    return {
      metadata: { name: 'm', format_version },
      inputs: [{ name: 'x' }],
      nodes: [{ name: 'lin', domain: 'omle.ml', op: 'Linear', inputs: [{ name: 'x' }], outputs,
        linear: { coefficients: { id: 'w' }, ...linearBody } } as unknown as Node],
    } as unknown as OMLEModel;
  }
  const ruleErrors = (m: OMLEModel, rule: string) =>
    validate(m).errors.filter(e => e.message.includes(`rule ${rule}`));

  test('a TRANSFORM Linear with one TRANSFORMED_VALUE or unset-role output passes', () => {
    for (const role of ['TRANSFORMED_VALUE', undefined]) {
      const m = linear({ task_type: 'TRANSFORM' }, [{ name: 'y', role } as NodeOutput]);
      expect(validate(m).errors.filter(e => /rule 16\./.test(e.message))).toEqual([]);
    }
  });

  test('a Linear needs a task type', () => {
    expect(ruleErrors(linear({}), '16.3.5')).toHaveLength(1);
  });

  test('in a 0.6 document a Linear without a task type is a TRANSFORM, as 0.6 wrote it', () => {
    for (const role of ['TRANSFORMED_VALUE', undefined]) {
      const m = linear({}, [{ name: 'y', role } as NodeOutput], '0.6.2');
      expect(validate(m).errors.filter(e => /rule 16\./.test(e.message))).toEqual([]);
    }
    // Checked as one.
    expect(ruleErrors(linear({ post_transform: 'SIGMOID' }, [{ name: 'y' }], '0.6.2'), '16.3.6')).toHaveLength(1);
    // Any other had no task-type rule in 0.6.
    const pred = linear({}, [{ name: 'y', role: 'PREDICTION' } as NodeOutput], '0.6.2');
    expect(validate(pred).errors.filter(e => /rule 16\./.test(e.message))).toEqual([]);
  });

  test('a TRANSFORM Linear predicts nothing', () => {
    expect(ruleErrors(linear({ task_type: 'TRANSFORM' },
      [{ name: 'y' }, { name: 'p', role: 'PROBABILITY' }]), '16.3.6').length).toBeGreaterThan(0);
    expect(ruleErrors(linear({ task_type: 'TRANSFORM', post_transform: 'SIGMOID' }), '16.3.6')).toHaveLength(1);
    expect(ruleErrors(linear({ task_type: 'TRANSFORM' },
      [{ name: 'y', binding: { target_name: 't' } }]), '16.3.6')).toHaveLength(1);
  });

  test('only a transform gives TRANSFORMED_VALUE', () => {
    expect(ruleErrors(linear({ task_type: 'REGRESSION' },
      [{ name: 'y', role: 'TRANSFORMED_VALUE' }]), '16.3.7')).toHaveLength(1);
  });

  test('TRANSFORM is for Linear only, in composites too', () => {
    const m = linear({ task_type: 'TRANSFORM' });
    m.nodes!.push({ name: 'c', inputs: [{ name: 'x' }], outputs: [{ name: 'z' }],
      composite: { nodes: [{ name: 't', op: 'Tree', outputs: [{ name: 'q' }],
        tree: { task_type: 'TRANSFORM' } }] } } as unknown as Node);
    const errs = ruleErrors(m, '16.0.1');
    expect(errs.map(e => e.path)).toEqual(['nodes[1].composite.nodes[0].tree.task_type']);
  });
});
