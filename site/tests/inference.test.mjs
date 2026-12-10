import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { forecast, preprocess, eligibleCases, reviewCounts } from '../public/inference.js';
const asset = async name => readFile(new URL('../public/assets/'+name, import.meta.url));
const json = async name => JSON.parse(await asset(name));
const model = await json('model.json');
const asBuffer = b => b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
const weights = new Float32Array(asBuffer(await asset('weights.bin')));
const inputs = new Float64Array(asBuffer(await asset('inputs.bin')));
const cases = await json('cases.json');
const evidence = await json('evidence.json');
const manifest = await json('manifest.json');

test('browser forward pass agrees with saved Python forecasts on every test case', async () => {
  const expected = JSON.parse(await readFile(new URL('./expected.json', import.meta.url)));
  let maxCompact = 0, maxRidge = 0;
  assert.equal(cases.length, 1348);
  for (let i=0;i<cases.length;i++) {
    const p = forecast(inputs.subarray(i*121,(i+1)*121), model, weights);
    maxCompact = Math.max(maxCompact, Math.abs(p.compact-expected.compact[i]));
    maxRidge = Math.max(maxRidge, Math.abs(p.ridge-expected.ridge[i]));
  }
  assert.ok(maxCompact < 2e-4, `Compact difference: ${maxCompact}`);
  assert.ok(maxRidge < 2e-4, `Ridge difference: ${maxRidge}`);
  const report = {cases_checked:cases.length, maximum_compact_difference_kt:maxCompact,
    maximum_ridge_difference_kt:maxRidge, tolerance_kt:2e-4,
    source_prediction_sha256:manifest.source_prediction_sha256,
    weights_sha256:manifest.files['weights.bin'].sha256};
  await writeFile(new URL('../../results/web_inference_parity.json', import.meta.url), JSON.stringify(report,null,2)+'\n');
});

test('browser mean imputation matches a missing value replaced by its training mean', () => {
  const x = Array.from(inputs.subarray(0,121)); x[65] = NaN;
  const z = preprocess(x, model); assert.equal(z[65], 0);
  const missing = forecast(x, model, weights);
  x[65] = model.mean[65];
  assert.deepEqual(missing, forecast(x, model, weights));
});

test('export checksums and array dimensions match the manifest', async () => {
  for (const [name, entry] of Object.entries(manifest.files)) {
    const bytes = await asset(name);
    assert.equal(bytes.length, entry.bytes);
    assert.equal(createHash('sha256').update(bytes).digest('hex'), entry.sha256);
  }
  assert.equal(weights.length, 96771); assert.equal(inputs.length, 1348*121);
});

test('case filters, recorded examples and outcome ordering are consistent', async () => {
  assert.equal(eligibleCases(cases).length,876);
  assert.equal(eligibleCases(cases,true).length,1348);
  assert.equal(new Set(cases.map(c=>c.event_id)).size,1348);
  const observed = await json('observations.json'); assert.equal(observed.length,cases.length);
  const challenge = cases.find(c => c.event_id === evidence.featured.challenge);
  assert.equal(challenge.name,'Delta'); assert.equal(observed[challenge.index],60);
  const weakening = cases.find(c => c.event_id === evidence.featured.weakening);
  assert.equal(weakening.name, 'Marco'); assert.equal(observed[weakening.index], -30);
  cases.forEach((c,i) => {assert.equal(c.index,i); assert.equal(c.initial_kt,inputs[i*121]);});
});

test('review totals reconcile without confusing the two experimental models', () => {
  const lower = reviewCounts(evidence.screening.find(r=>r.rule==='validation_selected_review'));
  const strict = reviewCounts(evidence.screening.find(r=>r.rule==='default_30kt'));
  assert.deepEqual([lower.identified,lower.otherReviews,lower.missed,lower.totalReviews],[42,200,10,242]);
  assert.equal(lower.identified+lower.missed,52); assert.equal(lower.total,876);
  assert.equal(lower.identified-strict.identified,33);
  assert.equal(lower.totalReviews-strict.totalReviews,230);
  assert.equal(lower.identified+lower.otherReviews+lower.unreviewed,lower.total);
  assert.equal(evidence.error_bins.reduce((a,b)=>a+b),1348);
});
