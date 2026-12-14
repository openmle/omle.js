// Unit tests for src/validate.ts — metadata.format_version handling.
//
// The rule matches omle/_format.py: the same MAJOR as FORMAT_VERSION and a MINOR
// no newer (an older one keeps its meaning); anything else is a warning, and
// only for a model with no verification cases. FORMAT_VERSION is generated from omle.proto's header, and
// every version below is computed from it, so a format bump needs no edit here.

import { readFileSync, existsSync } from 'node:fs';
import { describe, test, expect } from 'vitest';
import { validate, isSupportedFormat, parseFormatVersion } from '../../src/validate.js';
import { FORMAT_VERSION } from '../../src/proto_descriptor.js';
import type { OMLEModel } from '../../src/ir.js';

const [MAJOR, MINOR] = parseFormatVersion(FORMAT_VERSION)!;
const NEWER_MINOR = `${MAJOR}.${MINOR + 1}.0`;
const NEWER_MAJOR = `${MAJOR + 1}.0.0`;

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
  test('the current version, a later patch, MAJOR.MINOR and every older MINOR are valid', () => {
    const older = Array.from({ length: MINOR }, (_, m) => `${MAJOR}.${m}.0`);
    for (const v of [FORMAT_VERSION, `${MAJOR}.${MINOR}.9`, `${MAJOR}.${MINOR}`, ...older]) {
      const { result, errors, warnings } = issuesFor(v);
      expect(errors).toEqual([]);
      expect(warnings).toEqual([]);
      expect(result.valid).toBe(true);
    }
  });

  test('a newer MINOR or another MAJOR warns, without failing the model', () => {
    const others = [NEWER_MINOR, NEWER_MAJOR];
    for (const v of others) {
      expect(isSupportedFormat(v)).toBe(false);
      const { result, errors, warnings } = issuesFor(v);
      expect(errors).toEqual([]);
      expect(warnings).toHaveLength(1);
      expect(warnings[0]?.message).toContain(v);
      expect(warnings[0]?.message).toContain(FORMAT_VERSION);
      expect(result.valid).toBe(true);
    }
  });

  test('verification cases silence the version warning', () => {
    const verification = { cases: [{ inputs: [], expected_outputs: [] }] } as unknown as OMLEModel['verification'];
    expect(issuesFor(NEWER_MINOR, verification).warnings).toEqual([]);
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
