/* Check that web/cfmodel.js gives the same answers as Python. Run export_web.py first. */
const fs = require("fs");
const path = require("path");
const CF = require("./cfmodel.js");

const dir = process.argv[2] || path.join(__dirname, "..", "runs", "web");
const read = (name) => JSON.parse(fs.readFileSync(path.join(dir, name), "utf8"));
const head = CF.loadHead(read("head.json"));
const demo = read("demo.json");
const fixture = read("parity.json");
const TOLERANCE = 1e-4;

let worst = { mean: 0, std: 0, truth: 0, effect: 0 };
fixture.queries.forEach((q, i) => {
  const img = demo.images[q.image];
  const p = CF.predict(head, img.logits, q);
  const t = CF.truth(head.scm, img.label, img.brightness, img.colorfulness, q);
  const e = CF.boostEffect(head.scm, img.label, img.colorfulness, q);
  worst.mean = Math.max(worst.mean, Math.abs(p.mean - fixture.pred_mean[i]));
  worst.std = Math.max(worst.std, Math.abs(p.std - fixture.pred_std[i]));
  worst.truth = Math.max(worst.truth, Math.abs(t - fixture.truth[i]));
  worst.effect = Math.max(worst.effect, Math.abs(e - fixture.true_boost_effect[i]));
});

const failed = Object.entries(worst).filter(([, v]) => !(v <= TOLERANCE));
console.log(`${fixture.queries.length} queries, largest differences:`, worst);
if (failed.length) {
  console.error("FAIL:", failed.map(([k]) => k).join(", "));
  process.exit(1);
}
console.log("PASS: JS and Python agree to 1e-4");
