/* The regression head and the simulated world (SCM) in the browser. Reads head.json from export_web.py. */
(function (root) {
  "use strict";

  /* float16 base64 to Float32Array */
  function decodeF16(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const half = new Uint16Array(bytes.buffer);
    const out = new Float32Array(half.length);
    for (let i = 0; i < half.length; i++) {
      const h = half[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
      if (e === 0) out[i] = s * Math.pow(2, -14) * (f / 1024);
      else if (e === 31) out[i] = f ? NaN : s * Infinity;
      else out[i] = s * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    return out;
  }

  /* erf, Numerical Recipes erfc (fractional error below 1.2e-7) */
  function erf(x) {
    const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
    const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
      t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return x >= 0 ? 1 - r : r - 1;
  }

  function gelu(x) { return 0.5 * x * (1 + erf(x / Math.SQRT2)); }

  function loadHead(json) {
    const members = json.members.map((layers) => layers.map((l) => ({
      rows: l.shape[0], cols: l.shape[1], w: decodeF16(l.w), b: decodeF16(l.b),
    })));
    return { members, mean: json.logit_mean, std: json.logit_std, bandScale: json.band_scale90, scm: json.scm };
  }

  function forward(layers, x) {
    let h = x;
    layers.forEach((l, k) => {
      const out = new Float64Array(l.rows);
      for (let r = 0; r < l.rows; r++) {
        let acc = l.b[r];
        const base = r * l.cols;
        for (let c = 0; c < l.cols; c++) acc += l.w[base + c] * h[c];
        out[r] = k < layers.length - 1 ? gelu(acc) : acc;
      }
      h = out;
    });
    return h[0];
  }

  /* facts: {boost, hour, caption, followers, weekend} */
  function inputs(head, logits, facts) {
    const angle = 2 * Math.PI * facts.hour / 24;
    const z = logits.map((v, i) => (v - head.mean[i]) / head.std[i]);
    return z.concat([Math.sin(angle), Math.cos(angle), facts.caption / 30, facts.followers - 4, facts.weekend, facts.boost]);
  }

  /* Ensemble prediction: mean, member standard deviation (n - 1) and each member's value */
  function predict(head, logits, facts) {
    const x = inputs(head, logits, facts);
    const values = head.members.map((m) => forward(m, x));
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    const variance = values.reduce((a, v) => a + (v - mean) * (v - mean), 0) / (values.length - 1);
    return { mean, std: Math.sqrt(variance), values };
  }

  function captionCurve(L) { return Math.log1p(L) - L / 20; }

  /* The true expected outcome without a boost, mu0 in vitcf/scm.py */
  function mu0(s, label, brightness, colorfulness, f) {
    return s.alpha[label] + 0.9 * (f.followers - 4) + 0.15 * brightness + 0.25 * colorfulness +
      s.amplitude[label] * Math.cos(2 * Math.PI * (f.hour - s.best_hour[label]) / 24) +
      s.beta[label] * captionCurve(f.caption) + 0.2 * f.weekend * s.pet[label];
  }

  /* The true effect of a boost, tau in vitcf/scm.py */
  function boostEffect(s, label, colorfulness, f) {
    return s.tau[label] + 0.3 * (1 - (f.followers - 4) / 2) +
      0.2 * Math.cos(2 * Math.PI * (f.hour - 20) / 24) * s.animal[label] + 0.1 * colorfulness;
  }

  function truth(s, label, brightness, colorfulness, f) {
    return mu0(s, label, brightness, colorfulness, f) + f.boost * boostEffect(s, label, colorfulness, f);
  }

  function softmax(logits) {
    const m = Math.max.apply(null, logits);
    const e = logits.map((v) => Math.exp(v - m));
    const sum = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / sum);
  }

  const api = { decodeF16, erf, loadHead, predict, truth, boostEffect, mu0, softmax };
  root.CF = api;
  if (typeof module === "object" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
