import test from 'node:test';
import assert from 'node:assert/strict';
import {projectCostText, runCostText} from '../src/keypoint_draft/static/costs.mjs';

const empty = {total_usd: '0', estimated_runs: 0, unknown_runs: 0, legacy_untracked: false};

test('per-run costs distinguish provider charges, estimates and no-charge runs', () => {
  assert.equal(runCostText({kind: 'reported', usd: '0.00004321'}), '$0.00004321 USD (provider-reported)');
  assert.equal(runCostText({kind: 'estimated', usd: '3E-10'}), '<$0.00000001 USD (estimated)');
  assert.equal(runCostText({kind: 'cached', usd: '0'}), '$0.00 USD (saved prediction)');
  assert.equal(runCostText({kind: 'demo', usd: '0'}), '$0.00 USD (offline demo)');
  assert.equal(runCostText({kind: 'rejected', usd: '0'}), '$0.00 USD (request rejected)');
  assert.equal(runCostText({kind: 'unknown', usd: null}), 'Cost unavailable');
});

test('project sums distinguish estimates and identify gaps in tracking', () => {
  assert.equal(projectCostText(empty), 'Project total $0.00 USD');
  assert.equal(projectCostText({...empty, total_usd: '0.35', estimated_runs: 2}), 'Estimated project total $0.35 USD');
  assert.equal(projectCostText({...empty, unknown_runs: 1}), 'Project cost unavailable · 1 unpriced run');
  assert.equal(projectCostText({...empty, unknown_runs: 1}, true), 'Project subtotal $0.00 USD · 1 run pending');
  assert.equal(projectCostText({...empty, total_usd: '0.80219', unknown_runs: 2}),
    'Project subtotal $0.80219 USD · 2 unpriced runs');
  assert.equal(projectCostText({...empty, total_usd: '0.05', estimated_runs: 1, unknown_runs: 1, legacy_untracked: true}),
    'Estimated project subtotal $0.05 USD · 1 unpriced run · excludes runs before cost tracking');
});
