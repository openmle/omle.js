// Validation for OMLE models.
//
// Produces a ValidationResult with errors and warnings.
// Does not throw — callers can decide how to handle issues.

import type { OMLEModel, Node, TensorRef, TensorValue, DefineFunction, Apply } from './ir.js';
import { expandNodeInputs, expandFeatures } from './resolve.js';
import { featureValueNames } from './features.js';
import { FORMAT_VERSION } from './proto_descriptor.js';
import { OPERATOR_NAMESPACES, FUNCTION_NAMESPACES } from './registry_names.js';

// ── Public types ──────────────────────────────────────────────────────────────

export interface ValidationIssue {
  severity: 'error' | 'warning';
  path: string;
  message: string;
}

export interface ValidationResult {
  valid: boolean;
  issues: ValidationIssue[];
  errors: ValidationIssue[];
  warnings: ValidationIssue[];
}

// ── Main entry point ──────────────────────────────────────────────────────────

export function validate(model: OMLEModel): ValidationResult {
  const issues: ValidationIssue[] = [];

  checkMetadata(model, issues);
  checkInputsOutputs(model, issues);
  checkTensorEntries(model, issues);
  checkFeatures(model, issues);
  checkNodes(model, issues);
  checkFunctions(model, issues);
  checkOutputResolution(model, issues);
  checkOperatorImports(model, issues);
  checkFunctionImports(model, issues);

  const errors = issues.filter(i => i.severity === 'error');
  const warnings = issues.filter(i => i.severity === 'warning');
  return { valid: errors.length === 0, issues, errors, warnings };
}

export function assertValid(model: OMLEModel): void {
  const result = validate(model);
  if (!result.valid) {
    const msgs = result.errors.map(e => `  [${e.path}] ${e.message}`).join('\n');
    throw new Error(`OMLE model is invalid:\n${msgs}`);
  }
}

// ── Checker helpers ───────────────────────────────────────────────────────────

function err(issues: ValidationIssue[], path: string, message: string) {
  issues.push({ severity: 'error', path, message });
}

function warn(issues: ValidationIssue[], path: string, message: string) {
  issues.push({ severity: 'warning', path, message });
}

/** `MAJOR[.MINOR[.PATCH]]` as numbers, or null; trailing parts default to 0. */
export function parseFormatVersion(value: string): [number, number, number] | null {
  if (!/^\d+(\.\d+){0,2}$/.test(value.trim())) return null;
  const n = value.trim().split('.').map(Number);
  while (n.length < 3) n.push(0);
  return [n[0]!, n[1]!, n[2]!];
}

/**
 * Whether this library reads a model declaring `value`, by the rule omle.proto
 * states (and omle/_format.py applies, so the two validators agree). Before 1.0
 * (MAJOR 0) every MINOR may renumber fields, so only FORMAT_VERSION's MINOR is
 * read; from 1.0, the same MAJOR and a MINOR no newer.
 */
export function isSupportedFormat(value: string): boolean {
  if (!value) return true;
  const v = parseFormatVersion(value);
  const cur = parseFormatVersion(FORMAT_VERSION);
  if (!v || !cur) return false;
  if (cur[0] === 0) return v[0] === 0 && v[1] === cur[1];
  return v[0] === cur[0] && v[1] <= cur[1];
}

function checkMetadata(model: OMLEModel, issues: ValidationIssue[]) {
  const ver = model.metadata?.format_version;
  if (!ver) {
    // An error, matching omle/validation.py — the two implementations must
    // agree on whether a given file is valid.
    err(issues, 'metadata.format_version', 'format_version must not be empty');
    return;
  }
  if (!parseFormatVersion(ver)) {
    err(issues, 'metadata.format_version', `Malformed format_version: ${ver}`);
    return;
  }
  // Before 1.0 another MINOR may number its fields differently, so nothing in
  // the document can be trusted, verification cases included: an error.
  if (!isSupportedFormat(ver) && parseFormatVersion(FORMAT_VERSION)![0] === 0) {
    err(issues, 'metadata.format_version',
      `format_version ${ver} is not ${FORMAT_VERSION}: before 1.0 a consumer reads only its own MINOR`);
    return;
  }
  // From 1.0: a warning, not an error, and only when the model carries no
  // verification cases: those let a runtime show it reads the model correctly,
  // whatever it declares. Matches omle/validation.py.
  if (!isSupportedFormat(ver) && !model.verification) {
    warn(
      issues,
      'metadata.format_version',
      `format_version ${ver} is not implemented by this library (${FORMAT_VERSION}), ` +
        'and the model carries no verification cases to confirm a consumer reads it correctly',
    );
  }
}

function checkInputsOutputs(model: OMLEModel, issues: ValidationIssue[]) {
  const inputNames = new Set<string>();
  for (const [i, inp] of (model.inputs ?? []).entries()) {
    if (!inp.name) {
      err(issues, `inputs[${i}].name`, 'Input name is required');
    } else if (inputNames.has(inp.name)) {
      err(issues, `inputs[${i}].name`, `Duplicate input name: ${inp.name}`);
    } else {
      inputNames.add(inp.name);
    }
  }

  const outputNames = new Set<string>();
  for (const [i, out] of (model.outputs ?? []).entries()) {
    if (!out.name) {
      err(issues, `outputs[${i}].name`, 'Output name is required');
    } else if (outputNames.has(out.name)) {
      err(issues, `outputs[${i}].name`, `Duplicate output name: ${out.name}`);
    } else {
      outputNames.add(out.name);
    }
  }
}

function checkTensorEntries(model: OMLEModel, issues: ValidationIssue[]) {
  const ids = new Set<string>();
  for (const [i, entry] of (model.tensor_entries ?? []).entries()) {
    if (!entry.id) {
      err(issues, `tensor_entries[${i}].id`, 'TensorEntry id is required');
    } else if (ids.has(entry.id)) {
      err(issues, `tensor_entries[${i}].id`, `Duplicate tensor entry id: ${entry.id}`);
    } else {
      ids.add(entry.id);
    }
    if (!entry.dense && !entry.sparse) {
      warn(issues, `tensor_entries[${i}]`, 'TensorEntry has neither dense nor sparse value');
    }
  }
}

/** Rules 4.1-4.3 (an input's features) and 4.6 (target names), as omle/validation.py. */
function checkFeatures(model: OMLEModel, issues: ValidationIssue[]) {
  for (const [i, inp] of (model.inputs ?? []).entries()) {
    const shape = inp.type?.shape ?? [];
    const column = shape.length <= 1;
    const width = column ? 1 : Number(shape[shape.length - 1]);
    const features = inp.features ?? [];
    if (column && features.length > 1) {
      err(issues, `inputs[${i}].features`, `An [N] input has at most one feature, got ${features.length}`);
    }
    const seen = new Set<string>();
    for (const [j, f] of features.entries()) {
      const path = `inputs[${i}].features[${j}]`;
      if (column) {
        if (f.name || f.range) {
          err(issues, path, `The feature of [N] input ${inp.name} sets no name or range: its name is the input's`);
        }
        continue;
      }
      const expanded = expandFeatures([f]);
      if (expanded.length === 0) {
        err(issues, path, 'Feature has no name or range set');
        continue;
      }
      for (const e of expanded) {
        if (seen.has(e.name!)) err(issues, path, `Duplicate feature name: ${e.name}`);
        seen.add(e.name!);
      }
      const start = f.index ?? 0;
      if (width > 0 && (start < 0 || start + expanded.length > width)) {
        err(issues, `${path}.index`,
          `Feature columns ${start}..${start + expanded.length - 1} fall outside input ${inp.name}'s ${width} columns`);
      }
    }
  }
  const targetNames = new Set<string>();
  for (const [i, t] of (model.targets ?? []).entries()) {
    if (!t.name) {
      err(issues, `targets[${i}].name`, 'Target name is required');
    } else if (targetNames.has(t.name)) {
      err(issues, `targets[${i}].name`, `Duplicate target name: ${t.name}`);
    } else {
      targetNames.add(t.name);
    }
  }
}

function checkNodes(model: OMLEModel, issues: ValidationIssue[]) {
  const tensorIds = new Set((model.tensor_entries ?? []).map(e => e.id));
  const available = new Set((model.inputs ?? []).map(i => i.name));

  // A matrix input's feature names
  for (const name of featureValueNames(model)) available.add(name);

  const nodeNames = new Set<string>();
  for (const [i, node] of (model.nodes ?? []).entries()) {
    const path = `nodes[${i}]`;
    if (!node.name) {
      err(issues, `${path}.name`, 'Node name is required');
    } else if (nodeNames.has(node.name)) {
      err(issues, `${path}.name`, `Duplicate node name: ${node.name}`);
    } else {
      nodeNames.add(node.name);
    }

    // Check inputs resolve
    const inputNames = expandNodeInputs(node.inputs ?? []);
    for (const name of inputNames) {
      if (!available.has(name)) {
        err(issues, `${path}.inputs`, `Input "${name}" is not available in scope`);
      }
    }

    // Check output name uniqueness
    const outNames = new Set<string>();
    for (const out of node.outputs ?? []) {
      if (!out.name) {
        err(issues, `${path}.outputs`, 'NodeOutput.name is required');
      } else if (outNames.has(out.name)) {
        err(issues, `${path}.outputs`, `Duplicate output name: ${out.name}`);
      } else {
        outNames.add(out.name);
        available.add(out.name);
      }
    }

    // Check TensorRefs in body
    checkNodeBodyRefs(node, path, tensorIds, issues);
  }
}

function checkNodeBodyRefs(
  node: Node,
  path: string,
  tensorIds: Set<string>,
  issues: ValidationIssue[],
) {
  function checkRef(tv: TensorValue | TensorRef | null | undefined, refPath: string) {
    if (!tv) return;
    // TensorValue: check tensor_ref if present; inline tensor needs no lookup
    if ('tensor_ref' in tv || 'tensor' in tv || 'sparse' in tv) {
      const ref = (tv as TensorValue).tensor_ref;
      if (ref && !tensorIds.has(ref.id)) {
        err(issues, refPath, `TensorRef "${ref.id}" not found in tensor_entries`);
      }
    } else {
      // Legacy TensorRef
      const ref = tv as TensorRef;
      if (!tensorIds.has(ref.id)) {
        err(issues, refPath, `TensorRef "${ref.id}" not found in tensor_entries`);
      }
    }
  }

  const b = node;
  if (b.linear) {
    checkRef(b.linear.coefficients, `${path}.linear.coefficients`);
  }
  if (b.tree_ensemble) {
    // no direct refs in tree ensemble body (trees are embedded)
  }
  if (b.neural_network) {
    for (const [i, layer] of (b.neural_network.layers ?? []).entries()) {
      checkRef(layer.weights, `${path}.neural_network.layers[${i}].weights`);
      // layer.bias is an inline Tensor, not a TensorRef — no ref check needed
    }
  }
  if (b.naive_bayes) {
    checkRef(b.naive_bayes.class_log_priors, `${path}.naive_bayes.class_log_priors`);
    const nb = b.naive_bayes;
    if (nb.gaussian) {
      checkRef(nb.gaussian.means, `${path}.naive_bayes.gaussian.means`);
      checkRef(nb.gaussian.variances, `${path}.naive_bayes.gaussian.variances`);
    }
    if (nb.multinomial) checkRef(nb.multinomial.feature_log_prob, `${path}.naive_bayes.multinomial.feature_log_prob`);
    if (nb.bernoulli) checkRef(nb.bernoulli.feature_log_prob, `${path}.naive_bayes.bernoulli.feature_log_prob`);
    if (nb.categorical) checkRef(nb.categorical.category_log_prob, `${path}.naive_bayes.categorical.category_log_prob`);
  }
  if (b.clustering) {
    if (b.clustering.prototype) checkRef(b.clustering.prototype.centers, `${path}.clustering.prototype.centers`);
    if (b.clustering.gaussian_mixture) {
      const gm = b.clustering.gaussian_mixture;
      checkRef(gm.weights, `${path}.clustering.gaussian_mixture.weights`);
      checkRef(gm.means, `${path}.clustering.gaussian_mixture.means`);
      checkRef(gm.covariances, `${path}.clustering.gaussian_mixture.covariances`);
    }
  }
  if (b.svm) {
    if (b.svm.linear) {
      checkRef(b.svm.linear.coefficients, `${path}.svm.linear.coefficients`);
    }
    if (b.svm.kernel) {
      checkRef(b.svm.kernel.support_vectors, `${path}.svm.kernel.support_vectors`);
      checkRef(b.svm.kernel.dual_coefficients, `${path}.svm.kernel.dual_coefficients`);
    }
  }
}

function checkFunctions(model: OMLEModel, issues: ValidationIssue[]) {
  const names = new Set<string>();
  for (const [i, fn] of (model.functions ?? []).entries()) {
    if (!fn.name) {
      err(issues, `functions[${i}].name`, 'DefineFunction name is required');
    } else if (names.has(fn.name)) {
      err(issues, `functions[${i}].name`, `Duplicate function name: ${fn.name}`);
    } else {
      names.add(fn.name);
    }
    // Check for duplicate param names
    const paramNames = new Set<string>();
    for (const [j, p] of (fn.parameters ?? []).entries()) {
      if (paramNames.has(p.name)) {
        err(issues, `functions[${i}].parameters[${j}].name`,
          `Duplicate parameter name: ${p.name}`);
      }
      paramNames.add(p.name);
    }
  }
  // Detect function call cycles (simple DFS)
  checkFunctionCycles(model.functions ?? [], issues);
}

function checkFunctionCycles(fns: DefineFunction[], issues: ValidationIssue[]) {
  const fnNames = new Set(fns.map(f => f.name));
  const callGraph = new Map<string, Set<string>>();

  function collectCalls(expr: unknown, callee: string) {
    if (!expr || typeof expr !== 'object') return;
    const e = expr as Record<string, unknown>;
    if (e['apply'] && typeof e['apply'] === 'object') {
      const apply = e['apply'] as Record<string, unknown>;
      if (typeof apply['function'] === 'string' && fnNames.has(apply['function'])) {
        const calls = callGraph.get(callee) ?? new Set<string>();
        calls.add(apply['function'] as string);
        callGraph.set(callee, calls);
      }
      if (Array.isArray(apply['arguments'])) {
        for (const arg of apply['arguments']) collectCalls(arg, callee);
      }
    }
  }

  for (const fn of fns) {
    if (!fn.name) continue;
    callGraph.set(fn.name, new Set());
    collectCalls(fn.body, fn.name);
  }

  // DFS cycle detection
  const visiting = new Set<string>();
  const visited = new Set<string>();
  function dfs(name: string): boolean {
    if (visiting.has(name)) return true;
    if (visited.has(name)) return false;
    visiting.add(name);
    for (const callee of callGraph.get(name) ?? []) {
      if (dfs(callee)) return true;
    }
    visiting.delete(name);
    visited.add(name);
    return false;
  }
  for (const fn of fns) {
    if (fn.name && dfs(fn.name)) {
      err(issues, `functions[${fn.name}]`, `Recursive function call detected in: ${fn.name}`);
    }
  }
}

function checkOutputResolution(model: OMLEModel, issues: ValidationIssue[]) {
  const available = new Set((model.inputs ?? []).map(i => i.name));
  for (const name of featureValueNames(model)) available.add(name);
  for (const node of model.nodes ?? []) {
    for (const out of node.outputs ?? []) {
      if (out.name) available.add(out.name);
    }
  }
  for (const [i, out] of (model.outputs ?? []).entries()) {
    if (out.name && !available.has(out.name)) {
      err(issues, `outputs[${i}].name`,
        `Output "${out.name}" does not resolve to any InputSpec or NodeOutput`);
    }
  }
}

// ── Imports (rule 2.2), as omle/validation.py ────────────────────────────────

/** [path, node] for every node, those inside composites included. */
function* walkNodes(nodes: Node[] | undefined, path = 'nodes'): Generator<[string, Node]> {
  for (const [i, node] of (nodes ?? []).entries()) {
    const p = `${path}[${i}]`;
    yield [p, node];
    if (node.composite) yield* walkNodes(node.composite.nodes, `${p}.composite.nodes`);
  }
}

/**
 * A node in a standard namespace, in a composite too, needs that namespace in
 * operator_imports, and its op must be one the namespace defines.
 */
function checkOperatorImports(model: OMLEModel, issues: ValidationIssue[]) {
  const declared = new Set((model.operator_imports ?? []).map(imp => imp.namespace));
  for (const [path, node] of walkNodes(model.nodes)) {
    const ns = node.domain;
    if (ns && Object.hasOwn(OPERATOR_NAMESPACES, ns) && !declared.has(ns)) {
      err(issues, `${path}.domain`,
        `Node "${node.name}" uses namespace "${ns}" which is not declared in operator_imports`);
    }
  }
  for (const [path, node] of walkNodes(model.nodes)) {
    const ns = node.domain;
    if (ns && node.op && Object.hasOwn(OPERATOR_NAMESPACES, ns)
        && !OPERATOR_NAMESPACES[ns]!.includes(node.op)) {
      err(issues, `${path}.op`, `Unknown operator "${node.op}" in namespace "${ns}"`);
    }
    // Cast: one output per input, in order (omle.core 0.4).
    if (ns === 'omle.core' && node.op === 'Cast') {
      const nIn = expandNodeInputs(node.inputs ?? []).length;
      const nOut = (node.outputs ?? []).length;
      if (nIn !== nOut) {
        err(issues, `${path}("${node.name}")`,
          `Cast: one output per input; the node has ${nIn} input${nIn === 1 ? '' : 's'} and ${nOut} output${nOut === 1 ? '' : 's'}`);
      }
    }
  }
}

/**
 * Every function an expression calls must come from an imported namespace,
 * unless the model defines it. A qualified name (`omle.functions.add` or
 * `omle.functions/add`) in a standard namespace needs that namespace imported
 * and must name one of its functions; an unqualified name must resolve in an
 * imported namespace. A vendor namespace's functions are not checked.
 */
function checkFunctionImports(model: OMLEModel, issues: ValidationIssue[]) {
  const imported = (model.function_imports ?? []).map(imp => imp.namespace);
  const local = new Set((model.functions ?? []).map(fn => fn.name));
  const defines = (ns: string, name: string) =>
    Object.hasOwn(FUNCTION_NAMESPACES, ns) && FUNCTION_NAMESPACES[ns]!.includes(name);

  function check(apply: Apply, path: string) {
    const name = apply.function;
    // Split at the last '.' if there is one, else the last '/', as omle does.
    const cut = name.includes('.') ? name.lastIndexOf('.') : name.lastIndexOf('/');
    const ns = cut >= 0 ? name.slice(0, cut) : null;
    if (local.has(name)) {
      // the model's own function
    } else if (ns !== null && Object.hasOwn(FUNCTION_NAMESPACES, ns)) {
      if (!imported.includes(ns)) {
        err(issues, path,
          `Function "${name}" is in namespace "${ns}", which is not declared in function_imports`);
      } else if (!defines(ns, name.slice(cut + 1))) {
        err(issues, path, `Function "${name}" is not defined in "${ns}"`);
      }
    } else if (ns === null && !imported.some(n => defines(n, name))) {
      err(issues, path,
        `Function "${name}" does not resolve in imported function namespaces [${imported.join(', ')}]`);
    }
    for (const [k, arg] of (apply.arguments ?? []).entries()) {
      if (arg.apply) check(arg.apply, `${path}.args[${k}]`);
    }
  }

  for (const [path, node] of walkNodes(model.nodes)) {
    for (const attr of node.attributes ?? []) {
      if (attr.expr?.apply) check(attr.expr.apply, `${path}("${node.name}").attrs["${attr.name}"]`);
    }
  }
  for (const [i, fn] of (model.functions ?? []).entries()) {
    if (fn.body?.apply) check(fn.body.apply, `functions[${i}]("${fn.name}").body`);
  }
}
