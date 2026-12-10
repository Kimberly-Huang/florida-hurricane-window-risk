// Saved training transforms and row-major dense layers; no observed outcomes enter inference.
export function preprocess(values, model) {
  if (values.length !== model.mean.length) throw new Error('Unexpected input count.');
  return Float32Array.from(values, (v, i) => ((Number.isFinite(v) ? v : model.mean[i]) - model.mean[i]) / model.scale[i]);
}

function dense(input, layer, weights, activation) {
  const out = new Float32Array(layer.rows);
  for (let r = 0; r < layer.rows; r++) {
    let sum = weights[layer.bias_offset + r];
    const start = layer.weight_offset + r * layer.cols;
    for (let c = 0; c < layer.cols; c++) sum += input[c] * weights[start + c];
    sum = Math.fround(sum);
    out[r] = activation === 'sigmoid' ? 1 / (1 + Math.exp(-sum)) : activation === 'relu' ? Math.max(0, sum) : sum;
  }
  return out;
}

export function forecast(values, model, weights) {
  const z = preprocess(values, model);
  const members = model.members.map(member => {
    let layer = z;
    member.layers.forEach((spec, i) => { layer = dense(layer, spec, weights, model.activations[i]); });
    return layer[0];
  });
  const compact = members.reduce((a, b) => a + b, 0) / members.length;
  const ridge = z.reduce((sum, v, i) => sum + v * model.ridge.coef[i], model.ridge.intercept);
  if (![compact, ridge].every(Number.isFinite)) throw new Error('Model returned a non-finite forecast.');
  return { compact, ridge };
}

export function eligibleCases(cases, includeInvest = false) {
  return cases.filter(c => includeInvest || !c.invest);
}

export function reviewCounts(row) {
  return { identified: row.true_positives, missed: row.false_negatives,
    otherReviews: row.false_positives, totalReviews: row.reviews,
    unreviewed: row.cases - row.reviews, total: row.cases };
}
