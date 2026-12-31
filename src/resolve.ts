// Reference resolution for OMLE models.
//
// Builds lookup structures and expands NameRange patterns so the engine and
// inspector never have to deal with indirection or inline expansion logic.

import type {
  OMLEModel, TensorEntry, TensorRef, Tensor, SparseTensor, TensorValue,
  NameRange, Feature, NodeInput, Node, NameRef, Expression, Predicate, InputSpec,
  NodeOutput,
} from './ir.js';

// ── Public types ──────────────────────────────────────────────────────────────

export interface ResolvedModel {
  model: OMLEModel;
  /** TensorEntry lookup by id */
  tensorIndex: Map<string, TensorEntry>;
  /** Topological execution order for top-level nodes */
  executionOrder: Node[];
  /** Names visible before any node runs: the inputs' (features add none) */
  schemaNames: Set<string>;
  /**
   * Field references (format 0.7): the columns to extract into the
   * namespace before a node of executionOrder (or of a composite in it) runs.
   * Its references to them read the extracted values.
   */
  fieldExtractions?: Map<Node, FieldExtraction[]>;
}

/** One column of a value, published under a name of its own for a field reference. */
export interface FieldExtraction {
  name: string;
  value: string;
  column: number;
}

// ── Main entry point ──────────────────────────────────────────────────────────

export function resolve(model: OMLEModel): ResolvedModel {
  const tensorIndex = buildTensorIndex(model);
  const schemaNames = buildSchemaNames(model);
  const fieldExtractions = new Map<Node, FieldExtraction[]>();
  const scope = new Map<string, ValueColumns>();
  for (const inp of model.inputs ?? []) scope.set(inp.name, inputColumns(inp));
  const executionOrder = resolveFieldRefs(topoSort(model.nodes ?? [], schemaNames), scope,
                                          fieldExtractions, 'graph');
  return { model, tensorIndex, executionOrder, schemaNames, fieldExtractions };
}

/**
 * Resolve a model's field references, throwing on the first that does not
 * name one column of an [N, D] value, or that a composite's input carries
 * (validation rules 8.9, 11.17). For validators; resolve() does the same.
 */
export function checkFieldReferences(model: OMLEModel): void {
  const scope = new Map<string, ValueColumns>();
  for (const inp of model.inputs ?? []) scope.set(inp.name, inputColumns(inp));
  const names = buildSchemaNames(model);
  resolveFieldRefs(topoSort(model.nodes ?? [], names), scope, new Map(), 'graph');
}

// ── Field references ──────────────────────────────────────────────────────────
//
// A NameRef with field set reads one named column of an [N, D] value: a
// NodeOutput's field_names, or a matrix input's feature names (validation
// rules 8.9-8.11). A node with one is replaced, in executionOrder, by a copy
// whose references name the extracted column instead; fieldExtractions says
// which columns to extract before it runs. TakeSlots "names" resolve against
// its own inputs' column names. The model itself is left as it is.

interface ValueColumns {
  column: boolean | null;  // declared [N] (null: undeclared)
  width: number;           // its slot count, -1 when unknown
  names: string[];         // per column, '' for an unnamed one
}

function declaredWidth(shape: number[]): number {
  if (shape.length <= 1) return 1;
  let w = 1;
  for (const d of shape.slice(1)) { if (d < 0) return -1; w *= d; }
  return w;
}

function inputColumns(inp: InputSpec): ValueColumns {
  const shape = inp.type?.shape ?? [];
  if (shape.length <= 1) return { column: true, width: 1, names: [inp.name] };
  const width = declaredWidth(shape);
  const names: string[] = width > 0 ? new Array<string>(width).fill('') : [];
  for (const f of expandFeatures(inp.features ?? [])) {
    const col = f.index ?? 0;
    while (names.length <= col) names.push('');
    names[col] = f.name ?? '';
  }
  return { column: false, width, names };
}

function outputColumns(out: NodeOutput): ValueColumns {
  const names = [...(out.field_names ?? [])];
  if (!out.type) return { column: null, width: -1, names };
  const shape = out.type.shape ?? [];
  return { column: shape.length <= 1, width: declaredWidth(shape), names };
}

function hasFieldRef(node: Node): boolean {
  if ((node.inputs ?? []).some(i => i.name?.field)) return true;
  let found = false;
  const ref = (r?: NameRef) => { if (r?.field) found = true; };
  const expr = (e?: Expression): void => {
    if (!e) return;
    ref(e.ref);
    for (const a of e.apply?.arguments ?? []) expr(a);
  };
  const pred = (p?: Predicate): void => {
    if (!p) return;
    ref(p.simple?.column);
    ref(p.simple_set?.column);
    for (const c of p.compound?.predicates ?? []) pred(c);
  };
  for (const a of node.attributes ?? []) { expr(a.expr); pred(a.predicate); }
  for (const t of [...(node.tree ? [node.tree] : []), ...(node.tree_ensemble?.trees ?? [])])
    for (const cp of t.complex_predicates ?? []) pred(cp.predicate);
  if (node.op === 'TakeSlots' && (node.attributes ?? []).some(a => a.name === 'names')) return true;
  return found || (node.composite?.nodes ?? []).some(hasFieldRef);
}

function fieldColumn(scope: Map<string, ValueColumns>, ref: NameRef, where: string): number {
  const label = `"${ref.value}" field "${ref.field}"`;
  const v = scope.get(ref.value);
  if (!v) throw new Error(`${where}: unknown input ${label}`);
  if (v.column) throw new Error(`${where}: ${label}: "${ref.value}" is an [N] value, which has no fields`);
  const hits = v.names.reduce((n, x) => n + (x === ref.field ? 1 : 0), 0);
  if (hits !== 1)
    throw new Error(`${where}: ${label}: ${hits === 0 ? 'no column of that name'
                                                      : `the name is given to ${hits} columns`}`);
  const col = v.names.indexOf(ref.field!);
  if (v.width >= 0 && col >= v.width)
    throw new Error(`${where}: ${label} is column ${col}, past its ${v.width} columns`);
  return col;
}

/** The flat slot names of a node's inputs, or null when one is not known. */
function slotNames(scope: Map<string, ValueColumns>, node: Node): string[] | null {
  const out: string[] = [];
  for (const inp of node.inputs ?? []) {
    if (!inp.name || inp.name.field) return null;
    const v = scope.get(inp.name.value);
    if (!v) return null;
    if (v.column || v.width === 1) {
      out.push(v.names.length === 1 && v.names[0] ? v.names[0] : inp.name.value);
      continue;
    }
    if (v.width < 0 || v.names.length !== v.width) return null;
    out.push(...v.names);
  }
  return out;
}

function resolveFieldRefs(nodes: Node[], scope: Map<string, ValueColumns>,
                          plans: Map<Node, FieldExtraction[]>, whereScope: string): Node[] {
  const made = new Map<string, string>();  // value + field -> extracted name
  return nodes.map(original => {
    const where = `${whereScope} / ${original.name}`;
    let node = original;
    if (hasFieldRef(original)) {
      node = structuredClone(original);
      const extracts: FieldExtraction[] = [];
      const use = (r?: NameRef) => {
        if (!r?.field) return;
        const column = fieldColumn(scope, r, where);
        const key = `${r.value}\u001f${r.field}`;
        let name = made.get(key);
        if (name === undefined) {
          name = `${r.value}[${r.field}]`;
          if (scope.has(name)) name = key;
          made.set(key, name);
          scope.set(name, { column: true, width: 1, names: [] });
        }
        extracts.push({ name, value: r.value, column });
        r.value = name;
        delete r.field;
      };
      if (node.composite) {
        // A composite's inputs are whole values (rule 11.17): its internal
        // nodes read fields of what it inherits, under its local names.
        const local = new Map<string, ValueColumns>();
        const alias = new Map((node.composite.input_aliases ?? []).map(a => [a.from_name, a.to_name]));
        for (const inp of node.inputs ?? []) {
          if (!inp.name) continue;
          if (inp.name.field)
            throw new Error(`${where}: a composite's input "${inp.name.value}" names field ` +
                            `"${inp.name.field}": its inputs are whole values`);
          const v = scope.get(inp.name.value);
          if (v) local.set(alias.get(inp.name.value) ?? inp.name.value, v);
        }
        node.composite.nodes = resolveFieldRefs(node.composite.nodes ?? [], local, plans, where);
      } else {
        for (const inp of node.inputs ?? []) use(inp.name);
        const expr = (e?: Expression): void => {
          if (!e) return;
          use(e.ref);
          for (const a of e.apply?.arguments ?? []) expr(a);
        };
        const pred = (p?: Predicate): void => {
          if (!p) return;
          use(p.simple?.column);
          use(p.simple_set?.column);
          for (const c of p.compound?.predicates ?? []) pred(c);
        };
        for (const a of node.attributes ?? []) { expr(a.expr); pred(a.predicate); }
        for (const t of [...(node.tree ? [node.tree] : []), ...(node.tree_ensemble?.trees ?? [])])
          for (const cp of t.complex_predicates ?? []) pred(cp.predicate);
        if (node.op === 'TakeSlots' && (!node.domain || node.domain === 'omle.core')) {
          const attr = (node.attributes ?? []).find(a => a.name === 'names');
          const slots = attr?.strings ? slotNames(scope, node) : null;
          if (attr?.strings && !slots)
            throw new Error(`${where}: TakeSlots names need its inputs' columns: each input ` +
                            'must declare its shape and name every column');
          if (attr && slots) {
            attr.ints = (attr.strings ?? []).map(nm => {
              const hits = slots.reduce((n, x) => n + (x === nm ? 1 : 0), 0);
              if (hits !== 1)
                throw new Error(`${where}: TakeSlots name "${nm}" names ` +
                                `${hits === 0 ? 'no column' : `${hits} columns`} of its inputs`);
              return slots.indexOf(nm ?? '');
            });
            attr.name = 'indices';
            delete attr.strings;
          }
        }
      }
      if (extracts.length > 0) plans.set(node, extracts);
    }
    for (const out of node.outputs ?? []) scope.set(out.name, outputColumns(out));
    return node;
  });
}

// ── TensorRef resolution ──────────────────────────────────────────────────────

export function resolveRef(ref: TensorRef, index: Map<string, TensorEntry>): TensorEntry {
  const entry = index.get(ref.id);
  if (!entry) throw new Error(`TensorRef not found: ${ref.id}`);
  return entry;
}

export function resolveRefDense(ref: TensorRef, index: Map<string, TensorEntry>): Tensor {
  const entry = resolveRef(ref, index);
  if (!entry.dense) throw new Error(`TensorEntry "${ref.id}" is not a dense tensor`);
  return entry.dense;
}

export function resolveRefSparse(ref: TensorRef, index: Map<string, TensorEntry>): SparseTensor {
  const entry = resolveRef(ref, index);
  if (!entry.sparse) throw new Error(`TensorEntry "${ref.id}" is not a sparse tensor`);
  return entry.sparse;
}

export function resolveTensorValue(
  tv: TensorValue | null | undefined,
  index: Map<string, TensorEntry>,
): Tensor | null {
  if (!tv) return null;
  if (tv.tensor) return tv.tensor;
  if (tv.tensor_ref) return resolveRefDense(tv.tensor_ref, index);
  return null;
}

export function resolveTensorValueSparse(
  tv: TensorValue | null | undefined,
  index: Map<string, TensorEntry>,
): SparseTensor | null {
  if (!tv) return null;
  if (tv.sparse) return tv.sparse;
  if (tv.tensor_ref) {
    const entry = index.get(tv.tensor_ref.id);
    if (entry?.sparse) return entry.sparse;
  }
  return null;
}

// ── NameRange expansion ───────────────────────────────────────────────────────

export function expandNameRange(range: NameRange): string[] {
  const names: string[] = [];
  const width = range.width ?? 0;
  // A decoded binary model leaves out a field at its default, so a range
  // starting at 0 has no start.
  for (let i = range.start ?? 0; i < (range.end ?? 0); i++) {
    const suffix = width > 0 ? String(i).padStart(width, '0') : String(i);
    names.push(`${range.prefix}${suffix}`);
  }
  return names;
}

export function expandNodeInputs(inputs: NodeInput[]): string[] {
  const names: string[] = [];
  for (const inp of inputs) {
    if (inp.name !== undefined) {
      names.push(inp.name.value);
    } else if (inp.range !== undefined) {
      names.push(...expandNameRange(inp.range));
    }
  }
  return names;
}

export function expandFeatures(features: Feature[]): Feature[] {
  const expanded: Feature[] = [];
  for (const f of features) {
    if (f.name !== undefined) {
      expanded.push(f);
    } else if (f.range !== undefined) {
      const names = expandNameRange(f.range);
      names.forEach((name, i) => {
        expanded.push({
          ...f,
          range: undefined,
          name,
          index: f.index !== undefined ? f.index + i : i,
        });
      });
    }
  }
  return expanded;
}

// ── Internal helpers ──────────────────────────────────────────────────────────

function buildTensorIndex(model: OMLEModel): Map<string, TensorEntry> {
  const idx = new Map<string, TensorEntry>();
  for (const entry of model.tensor_entries ?? []) {
    idx.set(entry.id, entry);
  }
  return idx;
}

function buildSchemaNames(model: OMLEModel): Set<string> {
  const names = new Set<string>();
  for (const inp of model.inputs ?? []) {
    names.add(inp.name);
  }
  return names;
}

function topoSort(nodes: Node[], initialNames: Set<string>): Node[] {
  const available = new Set(initialNames);
  const remaining = [...nodes];
  const ordered: Node[] = [];
  let changed = true;

  while (changed && remaining.length > 0) {
    changed = false;
    for (let i = remaining.length - 1; i >= 0; i--) {
      const node = remaining[i];
      const inputNames = expandNodeInputs(node.inputs ?? []);
      if (inputNames.every(n => available.has(n))) {
        ordered.push(node);
        for (const out of node.outputs ?? []) available.add(out.name);
        remaining.splice(i, 1);
        changed = true;
      }
    }
  }

  // Any remaining nodes have unresolved inputs — append in original order
  ordered.push(...remaining);
  return ordered;
}
