/* Interactive demos for the post. Needs cfmodel.js, head.json, demo.json and sprite.png in the same folder. */
(function () {
  "use strict";
  const script = document.currentScript;
  const base = script.src.replace(/[^/]*$/, "");
  const NS = "http://www.w3.org/2000/svg";
  const DEFAULT_FACTS = { boost: 0, hour: 12, caption: 15, followers: 4, weekend: 0 };

  /* Helpers */
  function el(tag, attrs, parent, text) {
    const node = tag.startsWith("svg:") ? document.createElementNS(NS, tag.slice(4)) : document.createElement(tag);
    Object.entries(attrs || {}).forEach(([k, v]) => node.setAttribute(k, v));
    if (text !== undefined) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  }
  const fmt = (v, d = 2) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d);
  const num = (v, d = 2) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(d);
  const hourText = (h) => {
    const hh = Math.floor(h) % 24, mm = Math.round((h - Math.floor(h)) * 60);
    return String(hh).padStart(2, "0") + ":" + String(mm % 60).padStart(2, "0");
  };
  const followersText = (f) => {
    const v = Math.pow(10, f);
    return v >= 1e6 ? (v / 1e6).toFixed(1) + "M" : v >= 1e3 ? Math.round(v / 1e3) + "k" : String(Math.round(v));
  };
  function linear(d0, d1, r0, r1) {
    const f = (v) => r0 + (v - d0) / (d1 - d0) * (r1 - r0);
    f.invert = (p) => d0 + (p - r0) / (r1 - r0) * (d1 - d0);
    return f;
  }
  function ticks(lo, hi, n) {
    const step0 = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0);
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function pathOf(points) { return points.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1)).join(""); }

  function tooltip(root) {
    const tip = el("div", { class: "cf-tip", hidden: "" }, root);
    return {
      show(html, x, y) {
        tip.innerHTML = html;
        tip.hidden = false;
        const r = root.getBoundingClientRect(), w = tip.offsetWidth;
        const left = Math.min(Math.max(x - r.left + 12, 4), r.width - w - 4);
        tip.style.left = left + "px";
        tip.style.top = (y - r.top - tip.offsetHeight - 10) + "px";
      },
      hide() { tip.hidden = true; },
    };
  }

  /* A line chart frame with y gridlines and an x axis */
  function frame(svg, o) {
    const x = linear(o.x0, o.x1, o.left, o.width - o.right);
    const y = linear(o.y0, o.y1, o.height - o.bottom, o.top);
    ticks(o.y0, o.y1, 4).forEach((v) => {
      el("svg:line", { class: "grid", x1: o.left, x2: o.width - o.right, y1: y(v), y2: y(v) }, svg);
      el("svg:text", { x: o.left - 6, y: y(v) + 4, "text-anchor": "end" }, svg, num(v, o.yDigits ?? 1));
    });
    el("svg:line", { class: "axis", x1: o.left, x2: o.width - o.right, y1: o.height - o.bottom, y2: o.height - o.bottom }, svg);
    (o.xTicks || ticks(o.x0, o.x1, 6)).forEach((v) => {
      el("svg:text", { x: x(v), y: o.height - o.bottom + 16, "text-anchor": "middle" }, svg, o.xFormat ? o.xFormat(v) : v);
    });
    if (o.xTitle) el("svg:text", { x: (o.left + o.width - o.right) / 2, y: o.height - 2, "text-anchor": "middle" }, svg, o.xTitle);
    if (o.yTitle) el("svg:text", { x: o.left, y: o.top - 8, "text-anchor": "start" }, svg, o.yTitle);
    return { x, y };
  }

  function sprite(node, data, index, size) {
    const cols = data.sprite_columns, rows = Math.ceil(data.images.length / cols);
    const r = Math.floor(index / cols), c = index % cols;
    node.style.backgroundImage = "url(" + base + "sprite.png)";
    node.style.backgroundSize = cols * size + "px " + rows * size + "px";
    node.style.backgroundPosition = -c * size + "px " + -r * size + "px";
  }

  function topProbs(container, classes, logits, label) {
    container.textContent = "";
    const p = window.CF.softmax(logits);
    p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 3).forEach(([v, i]) => {
      const row = el("div", { class: "cf-prob" }, container);
      el("span", {}, row, classes[i] + (i === label ? " ✓" : ""));
      const track = el("span", {}, row);
      el("span", { class: "bar", style: "display:block;width:" + Math.max(2, v * 100).toFixed(1) + "%" }, track);
      el("span", { class: "num" }, row, (v * 100).toFixed(1) + "%");
    });
  }

  function slider(parent, label, min, max, step, value, show) {
    const row = el("label", { class: "cf-control" }, parent);
    el("span", {}, row, label);
    const input = el("input", { type: "range", min, max, step, value }, row);
    const out = el("output", {}, row, show(+value));
    input.addEventListener("input", () => { out.textContent = show(+input.value); });
    return { input, set(v) { input.value = v; out.textContent = show(+v); }, get value() { return +input.value; } };
  }

  function check(parent, label, checked) {
    const row = el("label", {}, parent);
    const input = el("input", { type: "checkbox" }, row);
    input.checked = !!checked;
    row.appendChild(document.createTextNode(" " + label));
    return input;
  }

  /* Demo 1: counterfactual explorer */
  function explorer(root, head, data) {
    const S = head.scm, classes = S.classes, tip = tooltip(root);
    root.textContent = "";
    el("div", { class: "cf-label" }, root, "Pick a test image (× marks the ones the ViT gets wrong)");
    const grid = el("div", { class: "cf-grid", role: "group", "aria-label": "Demo images" }, root);
    const cols = el("div", { class: "cf-cols" }, root);
    const split = el("div", { class: "cf-split" }, cols), right = el("div", {}, cols);
    const pick = el("div", { class: "cf-pick" }, el("div", {}, split));
    const big = el("div", { class: "cf-big", role: "img" }, pick);
    const probsBox = el("div", { class: "cf-probs" }, pick);
    const left = el("div", {}, split);
    el("div", { class: "cf-label" }, left, "Change the facts the ViT never saw");
    const controls = el("div", { class: "cf-controls" }, left);
    const hour = slider(controls, "Hour", 0, 23.75, 0.25, 12, hourText);
    const caption = slider(controls, "Caption", 0, S.max_caption, 1, 15, (v) => v + " words");
    const followers = slider(controls, "Followers", 2, 6, 0.05, 4, followersText);
    const checks = el("div", { class: "cf-checks" }, controls);
    const boost = check(checks, "Paid boost", false);
    const weekend = check(checks, "Weekend", false);
    const reset = el("button", { type: "button", class: "cf-btn" }, checks, "Back to the observed post");

    const stats = el("div", { class: "cf-stats" }, right);
    const statBox = (label) => {
      const box = el("div", { class: "cf-stat" }, stats);
      el("div", { class: "cf-label" }, box, label);
      return { v: el("div", { class: "v" }, box), s: el("div", { class: "s" }, box) };
    };
    const sPred = statBox("Head predicts"), sTrue = statBox("True (simulated)"), sBoost = statBox("Boost effect");
    const svg = el("svg:svg", { class: "cf-chart", viewBox: "0 0 640 260", role: "img" }, right);
    const legend = el("div", { class: "cf-legend" }, right);
    legend.innerHTML = '<span><i class="l1"></i>Head (mean of 5, band)</span><span><i class="truth"></i>True value</span>';
    const note = el("p", { class: "cf-note" }, right);

    let current = 0;
    const thumbs = data.images.map((img, i) => {
      const correct = img.logits.indexOf(Math.max.apply(null, img.logits)) === img.label;
      const b = el("button", { type: "button", class: "cf-thumb" + (correct ? "" : " wrong"), "aria-pressed": "false",
        "aria-label": classes[img.label] + (correct ? "" : ", ViT wrong") }, grid);
      b.addEventListener("click", () => select(i));
      return b;
    });
    thumbs.forEach((b, i) => { const w = b.getBoundingClientRect().width || 40; sprite(b, data, i, w); });
    window.addEventListener("resize", () => thumbs.forEach((b, i) => sprite(b, data, i, b.getBoundingClientRect().width)));

    function facts() {
      return { boost: boost.checked ? 1 : 0, hour: hour.value, caption: caption.value, followers: followers.value, weekend: weekend.checked ? 1 : 0 };
    }

    function select(i) {
      current = i;
      thumbs.forEach((b, j) => b.setAttribute("aria-pressed", String(i === j)));
      const img = data.images[i];
      sprite(big, data, i, 96);
      big.setAttribute("aria-label", "A CIFAR-10 " + classes[img.label]);
      topProbs(probsBox, classes, img.logits, img.label);
      const p = img.post;
      hour.set(p.hour); caption.set(p.caption); followers.set(p.followers);
      boost.checked = p.boost > 0.5; weekend.checked = p.weekend > 0.5;
      update();
    }

    function update() {
      const img = data.images[current], f = facts();
      const pred = window.CF.predict(head, img.logits, f);
      const t = window.CF.truth(S, img.label, img.brightness, img.colorfulness, f);
      const half = 1.645 * head.bandScale * pred.std;
      sPred.v.textContent = num(pred.mean); sPred.s.textContent = "band ±" + half.toFixed(2);
      sTrue.v.textContent = num(t); sTrue.s.textContent = "error " + fmt(pred.mean - t);
      const on = window.CF.predict(head, img.logits, Object.assign({}, f, { boost: 1 }));
      const off = window.CF.predict(head, img.logits, Object.assign({}, f, { boost: 0 }));
      const trueEffect = window.CF.boostEffect(S, img.label, img.colorfulness, f);
      sBoost.v.textContent = fmt(on.mean - off.mean); sBoost.s.textContent = "true " + fmt(trueEffect);
      const p = img.post;
      note.textContent = "Observed post: " + hourText(p.hour) + ", " + p.caption + " words, " + followersText(p.followers) +
        " followers" + (p.boost ? ", boosted" : "") + (p.weekend ? ", weekend" : "") + ". Recorded engagement " + num(img.y) +
        " (includes noise). Engagement is log scale, so +0.5 is about 1.65× more.";
      drawHours(img, f);
    }

    function drawHours(img, f) {
      svg.textContent = "";
      const hours = [];
      for (let h = 0; h <= 24.001; h += 0.5) hours.push(h);
      const preds = hours.map((h) => window.CF.predict(head, img.logits, Object.assign({}, f, { hour: h % 24 })));
      const truths = hours.map((h) => window.CF.truth(S, img.label, img.brightness, img.colorfulness, Object.assign({}, f, { hour: h % 24 })));
      const lo = preds.map((p) => p.mean - 1.645 * head.bandScale * p.std), hi = preds.map((p) => p.mean + 1.645 * head.bandScale * p.std);
      const all = lo.concat(hi, truths);
      const y0 = Math.floor(Math.min.apply(null, all) * 2) / 2, y1 = Math.ceil(Math.max.apply(null, all) * 2) / 2;
      const o = { x0: 0, x1: 24, y0, y1, left: 40, right: 56, top: 22, bottom: 34, width: 640, height: 260,
        xTicks: [0, 4, 8, 12, 16, 20, 24], xFormat: (v) => String(v).padStart(2, "0") + ":00", xTitle: "Posting hour, other facts as set",
        yTitle: "Engagement (log)" };
      const { x, y } = frame(svg, o);
      const bandPts = hours.map((h, i) => [x(h), y(hi[i])]).concat(hours.map((h, i) => [x(h), y(lo[i])]).reverse());
      el("svg:path", { class: "band", d: pathOf(bandPts) + "Z" }, svg);
      el("svg:path", { class: "truth", fill: "none", d: pathOf(hours.map((h, i) => [x(h), y(truths[i])])) }, svg);
      el("svg:path", { class: "s1", d: pathOf(hours.map((h, i) => [x(h), y(preds[i].mean)])) }, svg);
      const lastP = y(preds[preds.length - 1].mean), lastT = y(truths[truths.length - 1]);
      const gap = Math.abs(lastP - lastT) < 14 ? (lastP < lastT ? -7 : 7) : 0;
      el("svg:text", { class: "lbl", x: o.width - o.right + 6, y: lastP + 4 + gap }, svg, "head");
      el("svg:text", { class: "lbl", x: o.width - o.right + 6, y: lastT + 4 - gap }, svg, "true");
      const cur = el("svg:line", { class: "cursor", x1: x(f.hour), x2: x(f.hour), y1: o.top, y2: o.height - o.bottom }, svg);
      const fp = window.CF.predict(head, img.logits, f);
      el("svg:circle", { class: "dot1", cx: x(f.hour), cy: y(fp.mean), r: 5 }, svg);
      const hit = el("svg:rect", { class: "hit", x: o.left, y: o.top, width: o.width - o.left - o.right, height: o.height - o.top - o.bottom }, svg);
      hit.addEventListener("pointermove", (ev) => {
        const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * (640 / r.width);
        const h = Math.max(0, Math.min(24, x.invert(px))), i = Math.round(h * 2);
        cur.setAttribute("x1", x(hours[i])); cur.setAttribute("x2", x(hours[i]));
        tip.show(hourText(hours[i] % 24) + "<br>head " + num(preds[i].mean) + "<br>true " + num(truths[i]), ev.clientX, ev.clientY);
      });
      hit.addEventListener("pointerleave", () => { tip.hide(); cur.setAttribute("x1", x(f.hour)); cur.setAttribute("x2", x(f.hour)); });
    }

    [hour, caption, followers].forEach((s) => s.input.addEventListener("input", update));
    [boost, weekend].forEach((c) => c.addEventListener("change", update));
    reset.addEventListener("click", () => select(current));
    const startAt = data.images.findIndex((img) => img.label === 3);
    select(startAt < 0 ? 0 : startAt);
  }

  /* Demo 2: content mixer */
  function mixer(root, head, data) {
    const S = head.scm, classes = S.classes, tip = tooltip(root);
    root.textContent = "";
    const pickers = el("div", { class: "cf-checks" }, root);
    const options = data.images.map((img, i) => classes[img.label] + " #" + (i + 1));
    const select = (label, value) => {
      const wrap = el("label", {}, pickers, label + " ");
      const s = el("select", {}, wrap);
      options.forEach((o, i) => el("option", { value: i }, s, o));
      s.value = value;
      return s;
    };
    const firstOf = (c) => Math.max(0, data.images.findIndex((img) => img.label === c));
    const a = select("Image A", firstOf(3)), b = select("Image B", firstOf(9));
    const cols = el("div", { class: "cf-cols" }, root);
    const split = el("div", { class: "cf-split" }, cols), right = el("div", {}, cols);
    const left = el("div", {}, split), probsCol = el("div", {}, split);
    const pics = el("div", { class: "cf-pick" }, left);
    const bigA = el("div", { class: "cf-big", role: "img" }, pics), bigB = el("div", { class: "cf-big", role: "img" }, pics);
    const controls = el("div", { class: "cf-controls" }, left);
    const mix = slider(controls, "Blend", 0, 1, 0.05, 0, (v) => Math.round((1 - v) * 100) + "% A");
    el("div", { class: "cf-label" }, probsCol, "ViT output of the blend");
    const probsBox = el("div", { class: "cf-probs" }, probsCol);
    const stats = el("div", { class: "cf-stats" }, right);
    const box = (label) => { const d = el("div", { class: "cf-stat" }, stats); el("div", { class: "cf-label" }, d, label); return { v: el("div", { class: "v" }, d), s: el("div", { class: "s" }, d) }; };
    const sBoost = box("Boost effect"), sBest = box("Best hour"), sCap = box("+20 words");
    const svg = el("svg:svg", { class: "cf-chart", viewBox: "0 0 640 260", role: "img" }, right);
    const legend = el("div", { class: "cf-legend" }, right);
    legend.innerHTML = '<span><i class="l1"></i>Head on the blended logits</span><span><i class="l2 dash"></i>True curve of A</span><span><i class="l3 dot"></i>True curve of B</span>';
    el("p", { class: "cf-note" }, right, "Fixed facts: weekday, 15-word caption, 10k followers, no boost. The blend exists only in logit space, so it has no true value of its own.");

    function blended() {
      const A = data.images[+a.value], B = data.images[+b.value], t = mix.value;
      return { A, B, t, logits: A.logits.map((v, i) => (1 - t) * v + t * B.logits[i]) };
    }
    function update() {
      const { A, B, t, logits } = blended();
      sprite(bigA, data, +a.value, 96); sprite(bigB, data, +b.value, 96);
      bigA.setAttribute("aria-label", "Image A, a " + classes[A.label]); bigB.setAttribute("aria-label", "Image B, a " + classes[B.label]);
      bigA.style.opacity = (1 - t * 0.7).toFixed(2); bigB.style.opacity = (0.3 + t * 0.7).toFixed(2);
      topProbs(probsBox, classes, logits, -1);
      const f = DEFAULT_FACTS;
      const eff = window.CF.predict(head, logits, Object.assign({}, f, { boost: 1 })).mean - window.CF.predict(head, logits, f).mean;
      const tA = window.CF.boostEffect(S, A.label, A.colorfulness, f), tB = window.CF.boostEffect(S, B.label, B.colorfulness, f);
      sBoost.v.textContent = fmt(eff); sBoost.s.textContent = "true A " + fmt(tA) + " · B " + fmt(tB);
      const hours = [];
      for (let h = 0; h <= 24.001; h += 0.25) hours.push(h);
      const preds = hours.map((h) => window.CF.predict(head, logits, Object.assign({}, f, { hour: h % 24 })).mean);
      const best = hours[preds.indexOf(Math.max.apply(null, preds))] % 24;
      sBest.v.textContent = hourText(best);
      sBest.s.textContent = "true A " + hourText(S.best_hour[A.label]) + " · B " + hourText(S.best_hour[B.label]);
      const cap = window.CF.predict(head, logits, Object.assign({}, f, { caption: 35 })).mean - window.CF.predict(head, logits, f).mean;
      const capTrue = (L) => S.beta[L] * ((Math.log1p(35) - 35 / 20) - (Math.log1p(15) - 15 / 20));
      sCap.v.textContent = fmt(cap); sCap.s.textContent = "true A " + fmt(capTrue(A.label)) + " · B " + fmt(capTrue(B.label));
      const trueA = hours.map((h) => window.CF.truth(S, A.label, A.brightness, A.colorfulness, Object.assign({}, f, { hour: h % 24 })));
      const trueB = hours.map((h) => window.CF.truth(S, B.label, B.brightness, B.colorfulness, Object.assign({}, f, { hour: h % 24 })));
      svg.textContent = "";
      const all = preds.concat(trueA, trueB);
      const o = { x0: 0, x1: 24, y0: Math.floor(Math.min.apply(null, all) * 2) / 2, y1: Math.ceil(Math.max.apply(null, all) * 2) / 2,
        left: 40, right: 56, top: 22, bottom: 34, width: 640, height: 260, xTicks: [0, 4, 8, 12, 16, 20, 24],
        xFormat: (v) => String(v).padStart(2, "0") + ":00", xTitle: "Posting hour", yTitle: "Engagement (log)" };
      const { x, y } = frame(svg, o);
      el("svg:path", { class: "s2 dashed", d: pathOf(hours.map((h, i) => [x(h), y(trueA[i])])) }, svg);
      el("svg:path", { class: "s3 dotted", d: pathOf(hours.map((h, i) => [x(h), y(trueB[i])])) }, svg);
      el("svg:path", { class: "s1", d: pathOf(hours.map((h, i) => [x(h), y(preds[i])])) }, svg);
      const end = hours.length - 1;
      const labels = [["A", y(trueA[end])], ["B", y(trueB[end])], ["head", y(preds[end])]].sort((p, q) => p[1] - q[1]);
      for (let i = 1; i < labels.length; i++) labels[i][1] = Math.max(labels[i][1], labels[i - 1][1] + 13);
      labels.forEach(([text, py]) => el("svg:text", { class: "lbl", x: o.width - o.right + 6, y: py + 4 }, svg, text === "head" ? text : "true " + text));
      const cur = el("svg:line", { class: "cursor", x1: -10, x2: -10, y1: o.top, y2: o.height - o.bottom }, svg);
      const hit = el("svg:rect", { class: "hit", x: o.left, y: o.top, width: o.width - o.left - o.right, height: o.height - o.top - o.bottom }, svg);
      hit.addEventListener("pointermove", (ev) => {
        const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * (640 / r.width);
        const i = Math.round(Math.max(0, Math.min(24, x.invert(px))) * 4);
        cur.setAttribute("x1", x(hours[i])); cur.setAttribute("x2", x(hours[i]));
        tip.show(hourText(hours[i] % 24) + "<br>head " + num(preds[i]) + "<br>true A " + num(trueA[i]) + "<br>true B " + num(trueB[i]), ev.clientX, ev.clientY);
      });
      hit.addEventListener("pointerleave", () => { tip.hide(); cur.setAttribute("x1", -10); cur.setAttribute("x2", -10); });
    }
    [a, b].forEach((s) => s.addEventListener("change", update));
    mix.input.addEventListener("input", update);
    update();
  }

  /* Demo 3: confounding slider */
  function confounding(root, head, data) {
    const classes = head.scm.classes, rows = data.confounding.gammas, tip = tooltip(root);
    root.textContent = "";
    const controls = el("div", { class: "cf-controls" }, root);
    const g = slider(controls, "Confounding γ", 0, rows.length - 1, 1, 3, (i) => rows[i].gamma.toFixed(1));
    const cols = el("div", { class: "cf-cols" }, root);
    const left = el("div", {}, cols), right = el("div", {}, cols);
    el("div", { class: "cf-label" }, left, "Share of posts boosted, by class");
    const bars = el("svg:svg", { class: "cf-chart", viewBox: "0 0 640 200", role: "img", "aria-label": "Boost rate per class" }, left);
    el("div", { class: "cf-label" }, right, "Average boost effect: estimate vs truth");
    const dots = el("svg:svg", { class: "cf-chart", viewBox: "0 0 640 190", role: "img", "aria-label": "Average effect estimates" }, right);
    const legend = el("div", { class: "cf-legend" }, right);
    legend.innerHTML = '<span><i class="truth"></i>True average effect</span><span><i class="l1"></i>Mean of 3 seeds, ±1 std</span>';
    const details = el("details", {}, root);
    el("summary", {}, details, "Data table");
    const table = el("table", {}, details);
    const names = [["naive", "Boosted minus not boosted"], ["M0_gbm_facts_only", "Trees, facts only"], ["M2_slearner", "MLP on ViT logits"],
      ["M4_dragonnet", "DragonNet on logits"], ["M1_oracle", "MLP on true class"]];

    function update() {
      const r = rows[g.value];
      bars.textContent = "";
      const b = { left: 80, right: 50, top: 4, bottom: 22, width: 640, height: 200 };
      const x = linear(0, 1, b.left, b.width - b.right), band = (b.height - b.top - b.bottom) / 10;
      [0, 0.5, 1].forEach((v) => {
        el("svg:line", { class: "grid", x1: x(v), x2: x(v), y1: b.top, y2: b.height - b.bottom }, bars);
        el("svg:text", { x: x(v), y: b.height - 6, "text-anchor": "middle" }, bars, Math.round(v * 100) + "%");
      });
      r.boost_rate.forEach((v, i) => {
        const yy = b.top + i * band;
        el("svg:text", { x: b.left - 6, y: yy + band / 2 + 4, "text-anchor": "end" }, bars, classes[i]);
        const w = Math.max(1, x(v) - x(0));
        el("svg:path", { class: "bar1", d: `M${x(0)},${yy + 2}h${w - 4}a4,4 0 0 1 4,4v${band - 12}a4,4 0 0 1 -4,4h${-(w - 4)}Z` }, bars);
        el("svg:text", { x: x(v) + 4, y: yy + band / 2 + 4 }, bars, Math.round(v * 100) + "%");
      });
      dots.textContent = "";
      const vals = names.map(([k]) => (k === "naive" ? { ate: r.naive, std: 0 } : r.models[k]));
      const lo = Math.min(r.truth, ...vals.map((v) => v.ate - v.std)), hi = Math.max(r.truth, ...vals.map((v) => v.ate + v.std));
      const d = { left: 170, right: 20, top: 4, bottom: 24, width: 640, height: 190 };
      const xs = linear(Math.floor((lo - 0.05) * 10) / 10, Math.ceil((hi + 0.05) * 10) / 10, d.left, d.width - d.right);
      const rowH = (d.height - d.top - d.bottom) / names.length;
      ticks(Math.floor((lo - 0.05) * 10) / 10, Math.ceil((hi + 0.05) * 10) / 10, 4).forEach((v) => {
        el("svg:line", { class: "grid", x1: xs(v), x2: xs(v), y1: d.top, y2: d.height - d.bottom }, dots);
        el("svg:text", { x: xs(v), y: d.height - 6, "text-anchor": "middle" }, dots, num(v, 1));
      });
      el("svg:line", { class: "truth", x1: xs(r.truth), x2: xs(r.truth), y1: d.top, y2: d.height - d.bottom }, dots);
      names.forEach(([k, label], i) => {
        const v = vals[i], cy = d.top + (i + 0.5) * rowH;
        el("svg:text", { x: d.left - 8, y: cy + 4, "text-anchor": "end", class: k === "M2_slearner" ? "lbl" : "" }, dots, label);
        if (v.std > 0) el("svg:line", { class: "whisker", x1: xs(v.ate - v.std), x2: xs(v.ate + v.std), y1: cy, y2: cy }, dots);
        el("svg:circle", { class: "dot1", cx: xs(v.ate), cy, r: 6 }, dots);
        const hit = el("svg:rect", { class: "hit", x: d.left, y: cy - rowH / 2, width: d.width - d.left - d.right, height: rowH }, dots);
        hit.addEventListener("pointermove", (ev) => tip.show(label + "<br>estimate " + num(v.ate, 3) + (v.std ? " ± " + v.std.toFixed(3) : "") +
          "<br>truth " + num(r.truth, 3) + "<br>error " + fmt(v.ate - r.truth, 3), ev.clientX, ev.clientY));
        hit.addEventListener("pointerleave", () => tip.hide());
      });
      table.innerHTML = "<tr><th>Estimate (γ = " + r.gamma.toFixed(1) + ")</th><th>Average effect</th><th>Error</th></tr>" +
        names.map(([, label], i) => `<tr><td>${label}</td><td>${num(vals[i].ate, 3)}</td><td>${fmt(vals[i].ate - r.truth, 3)}</td></tr>`).join("") +
        `<tr><td>Truth</td><td>${num(r.truth, 3)}</td><td></td></tr>`;
    }
    g.input.addEventListener("input", update);
    update();
  }

  /* Demo 4: backbone ladder */
  function ladder(root, head, data) {
    const pts = data.ladder, tip = tooltip(root);
    root.textContent = "";
    const svg = el("svg:svg", { class: "cf-chart", viewBox: "0 0 560 260", role: "img", "aria-label": "Counterfactual error against ViT accuracy" }, root);
    const legend = el("div", { class: "cf-legend" }, root);
    legend.innerHTML = '<span><i class="l1"></i>Boost question</span><span><i class="l2 dash"></i>Hour question</span>';
    const series = [["pehe_boost", "s1", "dot1", "boost"], ["pehe_hour", "s2 dashed", "dot2", "hour"]];
    const all = pts.flatMap((p) => series.map(([k]) => p[k][0]));
    const o = { x0: 50, x1: 95, y0: 0, y1: Math.ceil(Math.max.apply(null, all) * 10 + 0.5) / 10, left: 40, right: 60, top: 22, bottom: 34,
      width: 560, height: 260, xTicks: [50, 60, 70, 80, 90], xFormat: (v) => v + "%", xTitle: "ViT test accuracy",
      yTitle: "Error of the predicted change (PEHE, lower is better)", yDigits: 2 };
    const { x, y } = frame(svg, o);
    const last = pts[pts.length - 1];
    const ends = series.map(([k, , , name]) => [name, y(last[k][0])]).sort((p, q) => p[1] - q[1]);
    if (ends[1][1] - ends[0][1] < 13) { const mid = (ends[0][1] + ends[1][1]) / 2; ends[0][1] = mid - 6.5; ends[1][1] = mid + 6.5; }
    series.forEach(([k, cls]) => el("svg:path", { class: cls, d: pathOf(pts.map((p) => [x(p.accuracy), y(p[k][0])])) }, svg));
    ends.forEach(([name, py]) => el("svg:text", { class: "lbl", x: x(last.accuracy) + 10, y: py + 4 }, svg, name));
    pts.forEach((p, i) => {
      series.forEach(([k, , dot]) => {
        el("svg:line", { class: "whisker", x1: x(p.accuracy), x2: x(p.accuracy), y1: y(p[k][0] - p[k][1]), y2: y(p[k][0] + p[k][1]) }, svg);
        el("svg:circle", { class: dot, cx: x(p.accuracy), cy: y(p[k][0]), r: 5 }, svg);
      });
      el("svg:text", { x: x(p.accuracy), y: o.height - o.bottom - 8 - (i % 2) * 14, "text-anchor": "middle" }, svg, p.backbone.replace("vit_", ""));
      const hit = el("svg:rect", { class: "hit", x: x(p.accuracy) - 22, y: o.top, width: 44, height: o.height - o.top - o.bottom }, svg);
      hit.addEventListener("pointermove", (ev) => tip.show(p.backbone + " · " + p.accuracy.toFixed(1) + "%<br>boost " + p.pehe_boost[0].toFixed(3) +
        " ± " + p.pehe_boost[1].toFixed(3) + "<br>hour " + p.pehe_hour[0].toFixed(3) + " ± " + p.pehe_hour[1].toFixed(3), ev.clientX, ev.clientY));
      hit.addEventListener("pointerleave", () => tip.hide());
    });
    const details = el("details", {}, root);
    el("summary", {}, details, "Data table");
    el("table", {}, details).innerHTML = "<tr><th>Backbone</th><th>Accuracy</th><th>PEHE boost</th><th>PEHE hour</th></tr>" +
      pts.map((p) => `<tr><td>${p.backbone}</td><td>${p.accuracy.toFixed(1)}%</td><td>${p.pehe_boost[0].toFixed(3)}</td><td>${p.pehe_hour[0].toFixed(3)}</td></tr>`).join("");
  }

  /* Start */
  const demos = { explorer, mixer, confounding, ladder };
  const roots = Array.from(document.querySelectorAll(".cf-demo[data-demo]"));
  if (!roots.length) return;
  Promise.all([fetch(base + "head.json").then((r) => r.json()), fetch(base + "demo.json").then((r) => r.json())])
    .then(([headJson, data]) => {
      const head = window.CF.loadHead(headJson);
      roots.forEach((root) => {
        try { demos[root.dataset.demo](root, head, data); } catch (err) { root.textContent = "This demo failed to load: " + err.message; }
      });
    })
    .catch((err) => roots.forEach((root) => { root.textContent = "This demo failed to load: " + err.message; }));
})();
