import { forecast, eligibleCases, reviewCounts } from './inference.js';

const $ = id => document.getElementById(id);
const MPH = 1852 / 1609.344;
const modelNames = { persistence:'Assume no change', ridge:'Simple statistical model', paper_mlp:'Paper-width neural network', compact_raw:'Compact neural network', compact_pca3:'Compact network · 3 summaries', compact_pca80:'Compact network · 20 summaries (80% PCA)' };
let cases = [], model, weights, inputs, evidence, observations, manifest;
let unit = 'mph', result = null, revealed = false, elapsed = 0;
const convert = n => n * (unit === 'mph' ? MPH : 1);
const value = n => convert(n).toFixed(1);
const unitName = () => unit === 'mph' ? 'mph' : 'kt';
const date = t => new Intl.DateTimeFormat('en-US', {month:'short',day:'numeric',year:'numeric',hour:'2-digit',minute:'2-digit',hourCycle:'h23',timeZone:'UTC'}).format(new Date(t)) + ' UTC';
const current = () => cases[Number($('time').value)];
function status(message) { $('status').textContent = message; }

async function loadJSON(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Unable to load ${path}. Reload the page to retry.`);
  return response.json();
}

async function verifiedAsset(name) {
  const response = await fetch('/assets/' + name);
  if (!response.ok) throw new Error(`Unable to load ${name}. Reload the page to retry.`);
  const buffer = await response.arrayBuffer();
  if (buffer.byteLength !== manifest.files[name].bytes) throw new Error(`Incomplete download: ${name}. Reload to retry.`);
  const digest = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', buffer)), v => v.toString(16).padStart(2, '0')).join('');
  if (digest !== manifest.files[name].sha256) throw new Error(`Data integrity check failed: ${name}. Reload to retry.`);
  return buffer;
}
const parse = buffer => JSON.parse(new TextDecoder().decode(buffer));

function updateStorms(preferred) {
  const available = eligibleCases(cases, $('invest').checked);
  const storms = [...new Map(available.map(c => [c.storm_id, c])).values()].sort((a,b) => b.year-a.year || a.name.localeCompare(b.name));
  $('storm').replaceChildren(...storms.map(c => new Option(`${c.name} · ${c.year}${c.invest ? ' · invest' : ''}`, c.storm_id)));
  if (preferred && storms.some(c => c.storm_id === preferred)) $('storm').value = preferred;
  $('case-note').textContent = `${available.length.toLocaleString()} forecast cases · ${storms.length} archive IDs`;
  updateTimes();
}

function updateTimes(index) {
  const available = cases.filter(c => c.storm_id === $('storm').value).sort((a,b) => a.time.localeCompare(b.time));
  $('time').replaceChildren(...available.map(c => new Option(date(c.time), c.index)));
  if (index !== undefined && available.some(c => c.index === index)) $('time').value = index;
  resetCase();
}

function resetCase() {
  result = null; revealed = false; $('before-run').hidden = false; $('after-run').hidden = true;
  $('outcome').hidden = true; $('reveal').hidden = false; $('reveal').disabled = false;
  $('reveal').textContent = 'Reveal the outcome';
  renderSnapshot();
  const c = current();
  for (const key of ['typical','challenge','weakening']) $(key).setAttribute('aria-pressed', String(evidence?.featured[key] === c.event_id));
  history.replaceState(null, '', `?case=${encodeURIComponent(c.event_id)}&unit=${unit}#explore`);
  status('Ready. Run the model, then reveal the historical outcome.');
}

function renderSnapshot() {
  const c = current(); if (!c) return;
  $('case-name').textContent = `${c.name} · ${c.year}`;
  $('case-date').textContent = date(c.time);
  $('initial').textContent = value(c.initial_kt);
  $('location').textContent = `${Math.abs(c.lat).toFixed(1)}°${c.lat >= 0 ? 'N' : 'S'} · ${Math.abs(c.lon).toFixed(1)}°${c.lon >= 0 ? 'E' : 'W'} · archived position`;
  $('case-identity').textContent = `Archive case: ${c.event_id}.${c.invest ? ' Investigation-stage IDs may be reused for different disturbances.' : ''}`;
  document.querySelectorAll('.unit-label').forEach(el => { el.textContent = unitName(); });
}

function runForecast() {
  $('run').disabled = true;
  try {
    const c = current(), start = performance.now();
    result = forecast(inputs.subarray(c.index * 121, (c.index + 1) * 121), model, weights);
    elapsed = performance.now() - start;
    history.replaceState(null, '', `?case=${encodeURIComponent(c.event_id)}&unit=${unit}#explore`);
    revealed = false; $('outcome').hidden = true; $('reveal').hidden = false;
    $('reveal').disabled = false; $('reveal').textContent = 'Reveal the outcome';
    $('before-run').hidden = true; $('after-run').hidden = false;
    renderForecast(); status(`Forecast complete for ${c.name}. Three networks ran in your browser; the historical outcome is still hidden.`);
  } catch (error) { result = null; status(error.message); }
  finally { $('run').disabled = false; }
}

function renderForecast() {
  if (!result) return;
  const c = current();
  $('predicted-wind').textContent = value(c.initial_kt + result.compact);
  $('change-text').textContent = `${result.compact >= 0 ? '+' : '−'}${value(Math.abs(result.compact))} ${unitName()} · ${result.compact >= 0 ? 'strengthening' : 'weakening'}`;
  $('elapsed').textContent = `${elapsed.toFixed(1)} ms · model computation only`;
  if (revealed) {
    const obs = observations[c.index], error = result.compact - obs;
    $('outcome-text').textContent = `Archived outcome: ${value(c.initial_kt + obs)} ${unitName()} · error ${value(Math.abs(error))} ${unitName()}`;
    const ri = obs >= 30;
    const direction = error > 0 ? 'overestimated' : 'underestimated';
    const baselineError = Math.abs(result.ridge - obs);
    $('case-lesson').textContent = `The model ${direction} the next-day wind by ${value(Math.abs(error))} ${unitName()}. ${ri ? 'The wind increased rapidly, and this forecast needs particular caution.' : 'This single example illustrates the model; it does not represent average accuracy.'}`;
  }
  renderChart();
}

function renderChart() {
  const c = current(), initial = convert(c.initial_kt), predicted = convert(c.initial_kt + result.compact);
  const observed = revealed ? convert(c.initial_kt + observations[c.index]) : null;
  const high = Math.max(initial, predicted, observed ?? 0) * 1.22 + 5;
  const low = Math.min(0, initial, predicted, observed ?? 0);
  const y = n => 175 - (n-low) / (high-low) * 145;
  const narrow = window.matchMedia('(max-width:700px)').matches;
  const width = narrow ? 330 : 490;
  const x0 = narrow ? 42 : 66, x1 = width - 66;
  const ticks = [low, (high+low)/2, high];
  let svg = `<svg viewBox="0 0 ${width} 224" role="img" aria-labelledby="chart-title chart-desc"><title id="chart-title">Wind speed at issue time and 24 hours later</title><desc id="chart-desc">Initial ${initial.toFixed(1)} ${unitName()}. Model forecast ${predicted.toFixed(1)} ${unitName()}.${revealed ? ` Archived outcome ${observed.toFixed(1)} ${unitName()}.` : ' Outcome not yet revealed.'}</desc>`;
  for (const tick of ticks) svg += `<line x1="${x0}" x2="${x1+20}" y1="${y(tick)}" y2="${y(tick)}" stroke="#d7e1e4"/><text x="${x0-12}" y="${y(tick)+4}" text-anchor="end" fill="#526973" font-size="13">${tick.toFixed(0)}</text>`;
  svg += `<text x="5" y="15" fill="#526973" font-size="12">${unitName()}</text><line x1="${x0}" x2="${x1}" y1="${y(initial)}" y2="${y(predicted)}" stroke="#087b73" stroke-width="3"/><circle cx="${x0}" cy="${y(initial)}" r="5" fill="#112f40"/><circle cx="${x1}" cy="${y(predicted)}" r="6" fill="#087b73"/>`;
  if (revealed) svg += `<line x1="${x0}" x2="${x1}" y1="${y(initial)}" y2="${y(observed)}" stroke="#ad4e2a" stroke-width="2.5" stroke-dasharray="5 5"/><rect x="${x1-5}" y="${y(observed)-5}" width="10" height="10" fill="#ad4e2a"/>`;
  const keyX = narrow ? 12 : 100, outcomeX = narrow ? 165 : 270;
  svg += `<text x="${x0}" y="196" text-anchor="middle" fill="#526973" font-size="13">Issue time</text><text x="${x1}" y="196" text-anchor="middle" fill="#526973" font-size="13">+24 hours</text><circle cx="${keyX}" cy="218" r="4" fill="#087b73"/><text x="${keyX+11}" y="222" fill="#183745" font-size="13">Model estimate</text>`;
  if (revealed) svg += `<rect x="${outcomeX}" y="214" width="8" height="8" fill="#ad4e2a"/><text x="${outcomeX+14}" y="222" fill="#183745" font-size="13">Archived outcome</text>`;
  $('wind-chart').innerHTML = svg + '</svg>';
}

function renderEvidence() {
  if (!evidence) return;
  const metric = Object.fromEntries(evidence.metrics.map(m => [m.model, m.mae_kt]));
  $('mean-error').textContent = value(metric.compact_raw);
  const strong = evidence.scenarios.find(r => r.cohort === 'non_invest_initial_96_to_300_kt' && r.model === 'compact_raw');
  $('strong-error').textContent = `${value(strong.mae_kt)} ${unitName()}`;
  $('comparison-bars').innerHTML = ['persistence','ridge','compact_raw'].map(name => `<div class="bar-item"><div class="bar-label"><span>${modelNames[name]}</span><b>${value(metric[name])} ${unitName()}</b></div><div class="bar-track"><div class="bar-fill ${name === 'compact_raw' ? 'main' : ''}" style="width:${metric[name]/12*100}%"></div></div></div>`).join('');
  const max = Math.max(...evidence.error_bins);
  const boundaries = [5,10,20].map(value);
  const labels = [`0–${boundaries[0]}`,`>${boundaries[0]}–${boundaries[1]}`,`>${boundaries[1]}–${boundaries[2]}`,`>${boundaries[2]}`];
  $('error-histogram').innerHTML = `<p class="small">How large were the errors? (${unitName()})</p>` + evidence.error_bins.map((count,i) => `<div class="hist-row"><span>${labels[i]}</span><div class="hist-track"><span style="width:${count/max*100}%"></span></div><span>${count}</span></div>`).join('') + '<p class="small">Counts of forecast cases, not distinct storms.</p>';
  $('all-models').innerHTML = evidence.metrics.map(m => `<tr><th scope="row">${modelNames[m.model]}</th><td>${m.mae_kt.toFixed(2)}</td><td>${(m.mae_kt*MPH).toFixed(2)}</td></tr>`).join('');
}

function renderReview() {
  if (!evidence) return;
  const selected = document.querySelector('input[name="rule"]:checked').value;
  const row = evidence.screening.find(r => r.rule === selected), c = reviewCounts(row);
  $('caught').innerHTML = `${c.identified}<span>/52</span>`; $('reviews').textContent = c.totalReviews;
  $('legend-caught').textContent = c.identified; $('legend-other').textContent = c.otherReviews;
  $('legend-missed').textContent = c.missed; $('legend-rest').textContent = c.unreviewed - c.missed;
  $('review-bar').innerHTML = [[c.identified,'caught'],[c.otherReviews,'other'],[c.missed,'missed'],[c.unreviewed-c.missed,'rest']].map(([n,cls])=>`<span class="${cls}" style="flex:${n}"></span>`).join('');
  $('review-bar').setAttribute('aria-label', `${c.total} cases: ${c.identified} rapid-intensification cases identified, ${c.otherReviews} reviewed without rapid intensification, ${c.missed} rapid-intensification cases missed, ${c.unreviewed-c.missed} others not reviewed.`);
  $('review-takeaway').textContent = selected === 'default_30kt' ? 'Only 12 reviews, but 43 of 52 rapid-intensification cases are missed. Less work comes with a substantial blind spot.' : 'Compared with the 30-knot rule: 33 more rapid-intensification cases identified, at the cost of 230 additional reviews.';
}

function pick(event, shouldRun = true) {
  const c = cases.find(c => c.event_id === event); if (!c) return false;
  if (c.invest) $('invest').checked = true;
  updateStorms(c.storm_id); updateTimes(c.index); if (shouldRun) runForecast(); return true;
}

$('storm').addEventListener('change', () => updateTimes());
$('time').addEventListener('change', resetCase);
$('invest').addEventListener('change', () => updateStorms($('storm').value));
$('run').addEventListener('click', runForecast);
for (const key of ['typical','challenge','weakening']) $(key).addEventListener('click', () => pick(evidence.featured[key]));
$('reveal').addEventListener('click', async () => {
  const event = current().event_id;
  $('reveal').disabled = true; $('reveal').textContent = 'Loading outcome…';
  try {
    if (!observations) observations = parse(await verifiedAsset('observations.json'));
    if (event !== current().event_id || !result) return;
    revealed = true; $('outcome').hidden = false; $('reveal').hidden = true;
    renderForecast(); status('Historical outcome revealed. Compare the model error with the archive and the baseline.');
  } catch (error) { status(error.message); $('reveal').disabled = false; $('reveal').textContent = 'Retry outcome'; }
});
document.querySelectorAll('input[name="unit"]').forEach(r => r.addEventListener('change', () => {
  unit = r.value; renderSnapshot(); renderForecast(); renderEvidence();
  if (cases.length) history.replaceState(null, '', `?case=${encodeURIComponent(current().event_id)}&unit=${unit}#explore`);
}));
document.querySelectorAll('input[name="rule"]').forEach(r => r.addEventListener('change', renderReview));
window.addEventListener('resize', () => { if (result) renderChart(); });
$('share').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText(location.href); status('Case link copied. The recipient can run the same archived inputs.'); }
  catch { status('Copy the URL from your browser’s address bar to share this case.'); }
});
$('download').addEventListener('click', () => {
  if (!result) return;
  const c = current();
  const output = {purpose:'Historical research replay; not operational guidance', case:c,
    model:'Final compact_raw ensemble; seeds 7, 23, 42; trained through 2018',
    predicted_change_kt:result.compact, predicted_wind_kt:c.initial_kt+result.compact,
    ridge_predicted_change_kt:result.ridge,
    ...(revealed ? {observed_change_kt:observations[c.index]} : {}),
    source_prediction_sha256:manifest.source_prediction_sha256,
    weights_sha256:manifest.files['weights.bin'].sha256,
    dataset:manifest.dataset, data_license:manifest.data_license};
  const blob = new Blob([JSON.stringify(output,null,2)+'\n'], {type:'application/json'});
  const url = URL.createObjectURL(blob), a = document.createElement('a');
  a.href = url; a.download = `hurricane-${c.event_id.replaceAll(':','-')}.json`; a.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);
  status('Research result downloaded in knots, with case identity and provenance.');
});

async function init() {
  try {
    const params = new URLSearchParams(location.search);
    const requested = params.get('case');
    unit = params.get('unit') === 'kt' ? 'kt' : 'mph';
    document.querySelector(`input[name="unit"][value="${unit}"]`).checked = true;
    manifest = await loadJSON('/assets/manifest.json');
    const buffers = await Promise.all(['cases.json','model.json','weights.bin','inputs.bin','evidence.json'].map(verifiedAsset));
    cases = parse(buffers[0]); model = parse(buffers[1]); weights = new Float32Array(buffers[2]); inputs = new Float64Array(buffers[3]); evidence = parse(buffers[4]);
    if (inputs.length !== cases.length*121 || model.members.length !== 3) throw new Error('Unexpected model export.');
    for (const id of ['storm','time','run','typical','challenge','weakening','invest']) $(id).disabled = false;
    if (!(requested && pick(requested, false))) {
      pick(evidence.featured.typical, false);
      if (requested) status('That case is not in this archive. Showing the documented starting example instead.');
    }
    // Avoid moving readers away from the introduction during first load.
    if (!requested) history.replaceState(null, '', location.pathname);
    renderEvidence(); renderReview(); runForecast();
  } catch (error) {
    status(error.message + ' Research links and explanations remain available.');
    $('case-note').textContent = 'Interactive assets unavailable';
  }
}
init();
