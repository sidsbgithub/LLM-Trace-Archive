/* Compare page: draws the CDFs of up to three traces as SVG, on axes fitted to the selected traces, with a crosshair
   that reads every line at the pointer, and fills the table of main numbers. The selection is kept in the URL
   (?traces=a,b,c); the hash names the open section. */
(function () {
  var D = JSON.parse(document.getElementById("compare-data").textContent);
  var bySlug = {};
  D.traces.forEach(function (t) { bySlug[t.slug] = t; });
  var selects = Array.prototype.slice.call(document.querySelectorAll(".compare-select"));
  var legend = document.getElementById("compare-legend");
  var table = document.getElementById("compare-stats");
  var DASH = { "-": "", "--": "6 3", ":": "2 3" };
  var NS = "http://www.w3.org/2000/svg";
  var INK = "#222222", MUTED = "#555555", GRID = "#e3e3e3", FRAME = "#9a9a9a";
  var M = { l: 54, r: 14, t: 10, b: 42 };
  var picked = [];

  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function swatch(i) {
    return '<svg class="swatch" width="28" height="10" aria-hidden="true"><line x1="1" y1="5" x2="27" y2="5" stroke="' +
      D.slots[i] + '" stroke-width="2.5" stroke-dasharray="' + DASH[D.dashes[i]] + '"/></svg>';
  }
  function el(name, attrs, parent) {
    var e = document.createElementNS(NS, name);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function num(v) {  // tick and readout labels: thousands separators, small values with two significant digits
    if (v === 0) return "0";
    if (Math.abs(v) >= 1) return v.toLocaleString("en-US", { maximumFractionDigits: Math.abs(v) >= 100 ? 0 : 2 });
    return String(+v.toPrecision(2));
  }

  /* x axis of the selected curves: logarithmic when the positive values span a factor of 100 or more (as on the
     trace pages), linear otherwise. */
  function xScale(curves, left, right) {
    var lo = Infinity, hi = -Infinity, min = Infinity;
    curves.forEach(function (c) {
      c.xs.forEach(function (x) { if (x > 0 && x < lo) lo = x; if (x > hi) hi = x; if (x < min) min = x; });
    });
    var w = right - left, s = { left: left, right: right };
    if (isFinite(lo) && hi / lo >= 100) {
      var a = Math.log10(lo / 1.3), b = Math.log10(hi * 1.3);
      s.log = true;
      s.px = function (x) { return left + (Math.log10(x) - a) / (b - a) * w; };
      s.inv = function (p) { return Math.pow(10, a + (p - left) / w * (b - a)); };
      var first = Math.ceil(a), last = Math.floor(b), every = Math.max(1, Math.ceil((last - first + 1) / Math.max(2, Math.floor(w / 60))));
      s.ticks = [];
      for (var k = first; k <= last; k += every) s.ticks.push(Math.pow(10, k));
    } else {
      // from 0, unless the values sit far from it (then the axis zooms in on them); one value gets a small margin
      var spread = hi - min, pad = spread > 0 ? spread * 0.08 : Math.max(1, Math.abs(hi) * 0.2);
      var a2 = min > 0 && min > spread ? min - pad : Math.min(0, min), b2 = hi + pad;
      var ints = curves.every(function (c) { return c.xs.every(function (x) { return x === Math.round(x); }); });
      s.log = false;
      s.px = function (x) { return left + (x - a2) / (b2 - a2) * w; };
      s.inv = function (p) { return a2 + (p - left) / w * (b2 - a2); };
      var raw = (b2 - a2) / Math.max(2, Math.floor(w / 70)), mag = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / mag;
      var step = mag * (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10);
      if (ints) step = Math.max(1, step);  // whole tokens, requests or seconds: no ticks between them
      s.ticks = [];
      for (var t = Math.ceil(a2 / step) * step; t <= b2 + 1e-9; t += step) s.ticks.push(+t.toPrecision(12));
    }
    return s;
  }

  function cdfAt(c, x) {  // share of the values <= x
    var lo = 0, hi = c.xs.length - 1, y = 0;
    while (lo <= hi) {
      var mid = (lo + hi) >> 1;
      if (c.xs[mid] <= x) { y = c.ys[mid]; lo = mid + 1; } else hi = mid - 1;
    }
    return y;
  }

  /* Step line of one CDF: it rises at the first value (from the share of values <= 0 on a log axis, which cannot be
     drawn there) and runs at 1 to the right edge after the last one. */
  function stepPath(c, s, py) {
    var d = "", y0 = 0;
    for (var i = 0; i < c.xs.length; i++) {
      if (s.log && c.xs[i] <= 0) { y0 = c.ys[i]; continue; }
      var X = s.px(c.xs[i]).toFixed(1);
      d += (d ? "H" + X : "M" + X + "," + py(y0).toFixed(1)) + "V" + py(c.ys[i]).toFixed(1);
    }
    return d ? d + "H" + s.right.toFixed(1) : "";
  }

  function draw(box) {
    var metric = box.dataset.metric, info = D.metrics[metric], W = box.clientWidth;
    if (!W) return;  // in a hidden tab; drawn when the tab opens
    var curves = [];
    picked.forEach(function (t, i) {
      var c = t && D.curves[metric][t.slug];
      if (c) curves.push({ t: t, i: i, xs: c[0], ys: c[1] });
    });
    box.innerHTML = "";
    if (!curves.length) return;
    var H = Math.max(220, Math.round(W * 0.66)), pw = W - M.l - M.r, ph = H - M.t - M.b;
    var s = xScale(curves, M.l, M.l + pw);
    var py = function (y) { return M.t + ph - y / 1.02 * ph; };
    var svg = el("svg", { width: W, height: H, viewBox: "0 0 " + W + " " + H, "class": "cdf-svg" }, box);
    var clip = "clip-" + metric;
    el("rect", { x: M.l, y: M.t, width: pw, height: ph }, el("clipPath", { id: clip }, el("defs", {}, svg)));

    [0, 0.25, 0.5, 0.75, 1].forEach(function (y) {
      el("line", { x1: M.l, x2: M.l + pw, y1: py(y), y2: py(y), stroke: GRID }, svg);
      el("text", { x: M.l - 6, y: py(y) + 4, "text-anchor": "end", fill: MUTED, "class": "tick" }, svg).textContent = y;
    });
    s.ticks.forEach(function (x) {
      var X = s.px(x);
      el("line", { x1: X, x2: X, y1: M.t, y2: M.t + ph, stroke: GRID }, svg);
      el("text", { x: X, y: M.t + ph + 15, "text-anchor": "middle", fill: MUTED, "class": "tick" }, svg).textContent = num(x);
    });
    el("rect", { x: M.l, y: M.t, width: pw, height: ph, fill: "none", stroke: FRAME }, svg);
    el("text", { x: M.l + pw / 2, y: H - 6, "text-anchor": "middle", fill: INK, "class": "axis" }, svg).textContent =
      info.x + (s.log ? ", log scale" : "");
    el("text", { transform: "translate(13," + (M.t + ph / 2) + ") rotate(-90)", "text-anchor": "middle", fill: INK, "class": "axis" }, svg).textContent = info.y;

    var lines = el("g", { "clip-path": "url(#" + clip + ")" }, svg);
    curves.forEach(function (c) {
      el("path", { d: stepPath(c, s, py), fill: "none", stroke: D.slots[c.i], "stroke-width": 2,
        "stroke-dasharray": DASH[D.dashes[c.i]], "stroke-linejoin": "round" }, lines);
    });

    // crosshair: a vertical rule, a dot on every line and a readout of the share at the pointer
    var cross = el("g", { visibility: "hidden" }, svg);
    var rule = el("line", { y1: M.t, y2: M.t + ph, stroke: MUTED, "stroke-width": 1 }, cross);
    var dots = curves.map(function (c) {
      return el("circle", { r: 4, fill: D.slots[c.i], stroke: "#fff", "stroke-width": 2 }, cross);
    });
    var tip = document.createElement("div");
    tip.className = "cdf-tip";
    tip.hidden = true;
    box.appendChild(tip);
    var hit = el("rect", { x: M.l, y: M.t, width: pw, height: ph, fill: "transparent", "class": "cdf-hit" }, svg);

    function move(e) {
      var r = svg.getBoundingClientRect(), X = Math.min(M.l + pw, Math.max(M.l, e.clientX - r.left));
      var x = s.inv(X);
      rule.setAttribute("x1", X);
      rule.setAttribute("x2", X);
      var rows = curves.map(function (c, k) {
        var y = cdfAt(c, x);
        dots[k].setAttribute("cx", X);
        dots[k].setAttribute("cy", py(y));
        return '<div class="row-item">' + swatch(c.i) + '<span class="name">' + esc(c.t.id) + '</span><span class="val">' +
          (y * 100).toFixed(1) + "%</span></div>";
      });
      cross.setAttribute("visibility", "visible");
      tip.innerHTML = '<div class="head">' + esc(info.x) + " &le; " + esc(num(+x.toPrecision(3))) + "</div>" + rows.join("");
      tip.hidden = false;
      var left = X + 14;
      if (left + tip.offsetWidth > W) left = Math.max(0, X - 14 - tip.offsetWidth);
      tip.style.left = left + "px";
      tip.style.top = M.t + 4 + "px";
    }
    function leave() { cross.setAttribute("visibility", "hidden"); tip.hidden = true; }
    hit.addEventListener("pointermove", move);
    hit.addEventListener("pointerdown", move);
    hit.addEventListener("pointerleave", leave);
  }

  function drawAll() {
    document.querySelectorAll(".cdf-chart").forEach(draw);
  }

  function update() {
    picked = selects.map(function (s) { return bySlug[s.value] || null; });

    legend.innerHTML = picked.map(function (t, i) {
      return t ? '<span class="item">' + swatch(i) + '<a href="' + esc(t.slug) + '.html">' + esc(t.id) + "</a></span>" : "";
    }).join("");

    var any = picked.some(Boolean);
    document.getElementById("compare-empty").hidden = any;
    document.querySelectorAll(".cdf-cell").forEach(function (cell) {
      var metric = cell.dataset.metric, have = [], missing = [];
      picked.forEach(function (t) { if (t) (D.curves[metric][t.slug] ? have : missing).push(t.id); });
      cell.hidden = !have.length;  // no selected trace has this metric: the graph is left out
      cell.querySelector(".compare-note").textContent = have.length && missing.length ? "No data for " + missing.join(", ") + "." : "";
    });
    drawAll();

    var cols = [];
    picked.forEach(function (t, i) { if (t) cols.push({ t: t, i: i }); });
    var keys = Object.keys(D.traces[0].stats);
    table.tHead.innerHTML = "<tr><th></th>" + cols.map(function (c) {
      return '<th class="trace num">' + swatch(c.i) + esc(c.t.id) + "</th>";
    }).join("") + "</tr>";
    table.tBodies[0].innerHTML = cols.length ? keys.map(function (k) {
      return "<tr><td>" + esc(k) + "</td>" + cols.map(function (c) {
        return '<td class="num">' + esc(c.t.stats[k] == null ? "-" : c.t.stats[k]) + "</td>";
      }).join("") + "</tr>";
    }).join("") : '<tr><td class="not-available">No trace selected.</td></tr>';

    history.replaceState(null, "", location.pathname + "?traces=" + selects.map(function (s) { return s.value; }).join(",") + location.hash);
  }

  var m = /[?&]traces=([^&#]*)/.exec(location.search);
  var fromUrl = m ? decodeURIComponent(m[1]).split(",") : [];
  var start = fromUrl.some(function (x) { return bySlug[x]; }) ? fromUrl : D["default"];
  selects.forEach(function (s, i) {
    s.value = bySlug[start[i]] ? start[i] : "";
    s.addEventListener("change", update);
  });
  update();

  var timer;
  window.addEventListener("resize", function () { clearTimeout(timer); timer = setTimeout(drawAll, 120); });
  if (window.jQuery) jQuery(document).on("shown.bs.tab", drawAll);  // a chart in a hidden tab has no width until shown
})();
