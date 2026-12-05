/* Interface for the respiratory motion explainer. Physics and calibration live in model.js. */
(function () {
  "use strict";
  var RM = window.RespMotion, P = RM.P;
  var C = { ink: "#0b1e33", muted: "#586577", accent: "#007a70", brand: "#01cfba", blue: "#2f5f9e", red: "#c8423b",
    line: "#d8dde4", grid: "#e9edf2", panel: "#f2f5f8", ghost: "#8a96a3" };
  var HCP_TR = { "3T": 0.72, "7T": 1.0 };
  var MM_PER_HZ = { "3T": 0.104, "7T": 0.067 }, LARMOR = { "3T": 123.25, "7T": 297.2 };
  var MAG = 300, WINDOW_S = 180;
  var THR_RANGE = { raw: [0.05, 0.5], pe_bandstop: [0.05, 0.5], field: [0.05, 0.5], lowpass: [0.01, 0.06] };
  var S = { scanner: "3T", pol: 1, sinc: true, rate: 17, tr: 0.72, bmi: 26, method: "raw",
    thr: { raw: 0.2, pe_bandstop: 0.2, field: 0.2, lowpass: 0.025 }, jerk: false, winStart: 470,
    cmd: "decensor", cmethod: "lowpass", fmt: "fmriprep" };

  function $(id) { return document.getElementById(id); }
  function all(sel) { return Array.prototype.slice.call(document.querySelectorAll(sel)); }
  function fmt(v, d) { return (+v).toFixed(d); }
  function bpm(hz) { return hz * 60; }
  function mmss(t) { var m = Math.floor(t / 60), s = Math.round(t - 60 * m); if (s === 60) { m++; s = 0; } return m + ":" + (s < 10 ? "0" : "") + s; }
  function polNames() { return S.scanner === "3T" ? ["LR", "RL"] : ["AP", "PA"]; }
  function peAxis() { return S.scanner === "3T" ? 0 : 1; }

  function setup(cv) {
    var dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = +cv.dataset.h;
    cv.style.height = h + "px";
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    var c = cv.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    c.font = "12px 'IBM Plex Sans', Helvetica, Arial, sans-serif";
    return { c: c, w: w, h: h };
  }

  // Analytic breath (unit RMS) for the animated views; volume value is the TR mean or midpoint.
  function resp(t, rate) { var ph = 2 * Math.PI * rate / 60 * t; return (Math.sin(ph) + 0.22 * Math.sin(2 * ph - 0.6)) / 0.7241; }
  function respVol(t, rate, tr, avg) {
    var t0 = Math.floor(t / tr) * tr;
    if (!avg) return resp(t0 + tr / 2, rate);
    var s = 0;
    for (var i = 0; i < 12; i++) s += resp(t0 + (i + 0.5) * tr / 12, rate);
    return s / 12;
  }
  function rawField(scanner) { return P.fieldGain3T * (scanner === "7T" ? P.ratio7T : 1); }
  function sincAt(tr) { return S.sinc ? RM.sinc(S.rate / 60 * tr) : 1; }

  // ------------------------------------------------------------------
  // 1. Polarity and scanner axis
  // ------------------------------------------------------------------
  var SVGNS = "http://www.w3.org/2000/svg";
  function el(name, attrs, parent) {
    var e = document.createElementNS(SVGNS, name);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  var BRAIN = [
    "M148,58 C110,56 72,80 64,124 C57,166 64,214 93,243 C113,261 135,262 148,254 Z",
    "M152,58 C190,56 228,80 236,124 C243,166 236,214 207,243 C187,261 165,262 152,254 Z"
  ];
  var GYRI = [
    "M82,108 C96,98 110,116 128,104", "M74,146 C92,136 104,156 126,144", "M78,186 C96,176 110,196 130,184",
    "M96,224 C108,214 122,230 136,220", "M218,108 C204,98 190,116 172,104", "M226,146 C208,136 196,156 174,144",
    "M222,186 C204,176 190,196 170,184", "M204,224 C192,214 178,230 164,220"
  ];
  var axial = {}, sag = {};
  function buildAxial() {
    var svg = $("axial");
    el("ellipse", { cx: 150, cy: 156, rx: 101, ry: 120, fill: "none", stroke: C.line, "stroke-width": 2 }, svg);
    el("path", { d: "M140,37 L150,22 L160,37", fill: "none", stroke: C.line, "stroke-width": 2 }, svg);
    var ghost = el("g", { opacity: 0.9 }, svg);
    BRAIN.forEach(function (d) { el("path", { d: d, fill: "none", stroke: C.ghost, "stroke-width": 1.2, "stroke-dasharray": "4 3" }, ghost); });
    axial.brain = el("g", {}, svg);
    BRAIN.forEach(function (d) { el("path", { d: d, fill: "rgba(1,207,186,0.10)", stroke: C.ink, "stroke-width": 1.7 }, axial.brain); });
    GYRI.forEach(function (d) { el("path", { d: d, fill: "none", stroke: C.ink, "stroke-width": 1, opacity: 0.55 }, axial.brain); });
    var txt = { "font-family": "IBM Plex Sans, sans-serif", "font-size": 13, fill: C.muted, "text-anchor": "middle" };
    el("text", Object.assign({ x: 150, y: 14 }, txt), svg).textContent = "A";
    el("text", Object.assign({ x: 16, y: 42 }, txt), svg).textContent = "L";
    el("text", Object.assign({ x: 284, y: 42 }, txt), svg).textContent = "R";
    var defs = el("defs", {}, svg), mk = el("marker", { id: "ah", viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 z", fill: C.accent }, mk);
    axial.arrowH = el("g", {}, svg);
    el("line", { x1: 82, y1: 290, x2: 218, y2: 290, stroke: C.accent, "stroke-width": 1.6, "marker-start": "url(#ah)", "marker-end": "url(#ah)" }, axial.arrowH);
    axial.arrowV = el("g", {}, svg);
    el("line", { x1: 284, y1: 92, x2: 284, y2: 222, stroke: C.accent, "stroke-width": 1.6, "marker-start": "url(#ah)", "marker-end": "url(#ah)" }, axial.arrowV);
    axial.peLabel = el("text", Object.assign({}, txt, { x: 150, y: 284, fill: C.accent, "font-size": 12 }), svg);
  }
  function buildSagittal() {
    var svg = $("sagittal");
    var defs = el("defs", {}, svg), cp = el("clipPath", { id: "boreClip" }, defs);
    el("rect", { x: 0, y: 46, width: 460, height: 208 }, cp);
    el("line", { x1: 0, y1: 46, x2: 330, y2: 46, stroke: C.line, "stroke-width": 2 }, svg);
    el("line", { x1: 0, y1: 254, x2: 330, y2: 254, stroke: C.line, "stroke-width": 2 }, svg);
    el("ellipse", { cx: 330, cy: 150, rx: 16, ry: 104, fill: "none", stroke: C.line, "stroke-width": 2 }, svg);
    el("rect", { x: 0, y: 206, width: 452, height: 8, fill: C.panel, stroke: C.line }, svg);
    sag.field = el("g", { fill: "none", stroke: C.accent, "stroke-width": 1.3, "stroke-dasharray": "3 4" }, svg);
    [0, 1, 2].forEach(function (i) { el("path", { d: "M" + (178 - 6 * i) + "," + (108 - 8 * i) + " Q" + (128 - 4 * i) + "," + (60 - 14 * i) + " " + (78 + 4 * i) + "," + (116 - 4 * i) }, sag.field); });
    sag.body = el("path", { fill: "rgba(11,30,51,0.05)", stroke: C.ink, "stroke-width": 1.7 }, svg);
    sag.lung = el("path", { fill: "rgba(47,95,158,0.12)", stroke: C.blue, "stroke-width": 1 }, svg);
    sag.head = el("g", {}, svg);
    el("circle", { cx: 66, cy: 168, r: 34, fill: "#fff", stroke: C.ink, "stroke-width": 1.7 }, sag.head);
    el("path", { d: "M62,134 L58,124 L70,131", fill: "#fff", stroke: C.ink, "stroke-width": 1.5 }, sag.head);
    el("path", { d: "M44,158 C52,146 74,144 86,156", fill: "none", stroke: C.ink, "stroke-width": 1, opacity: 0.5 }, sag.head);
    var txt = { "font-family": "IBM Plex Sans, sans-serif", "font-size": 12, fill: C.muted };
    el("text", Object.assign({ x: 8, y: 38 }, txt), svg).textContent = "scanner bore";
    sag.phase = el("text", Object.assign({ x: 452, y: 38, "text-anchor": "end" }, txt), svg);
    el("text", Object.assign({ x: 10, y: 238 }, txt), svg).textContent = "head nod: pitch and z";
    el("text", Object.assign({ x: 150, y: 238, fill: C.accent }, txt), svg).textContent = "chest field change reaches the head";
  }
  function bodyPath(b) {
    var lift = 9 * b, belly = 5 * b;
    return "M100,192 L100,150 C112,140 130," + (118 - lift) + " 180," + (110 - lift) + " C240," + (104 - lift) + " 280," + (118 - belly) +
      " 330," + (122 - belly) + " C380," + (126 - belly) + " 410,132 432,150 L432,204 L100,204 Z";
  }
  function lungPath(b) {
    var lift = 7 * b;
    return "M130,190 C126,160 140," + (132 - lift) + " 176," + (128 - lift) + " C214," + (126 - lift) + " 236,140 238,166 C240,184 226,194 200,194 C170,194 150,196 130,190 Z";
  }
  function drawViews(t) {
    var tr = S.tr, rv = respVol(t, S.rate, tr, S.sinc), rNow = resp(t, S.rate);
    var shiftMm = S.pol * rawField(S.scanner) * rv, px = shiftMm * MAG;
    axial.brain.setAttribute("transform", S.scanner === "3T" ? "translate(" + px + ",0)" : "translate(0," + (-px) + ")");
    // Supine side view: chest lift follows the breath, head pitches and slides along z.
    var b = (rNow + 1.4) / 2.8;
    sag.body.setAttribute("d", bodyPath(b));
    sag.lung.setAttribute("d", lungPath(b));
    var physR = rv, pitch = P.physGain[3] * MAG * physR, z = P.physGain[2] * MAG * physR;
    sag.head.setAttribute("transform", "translate(" + (-z) + ",0) rotate(" + (-pitch) + " 100 176)");
    sag.field.setAttribute("opacity", (0.15 + 0.6 * Math.max(0, Math.min(1, b))).toFixed(2));
    var d = resp(t + 0.05, S.rate) - rNow;
    sag.phase.textContent = d > 0 ? "breathing in" : "breathing out";
  }
  function drawTrace1(t) {
    var cv = $("trace1"), g = setup(cv), c = g.c, L = 52, R = g.w - 8, T = 10, B = g.h - 24, span = 20, ymax = 0.13;
    function X(tt) { return L + (tt - (t - span)) / span * (R - L); }
    function Y(v) { return (T + B) / 2 - v / ymax * (B - T) / 2; }
    c.strokeStyle = C.grid; c.lineWidth = 1; c.fillStyle = C.muted; c.textAlign = "right"; c.textBaseline = "middle";
    [-0.1, -0.05, 0, 0.05, 0.1].forEach(function (v) { c.beginPath(); c.moveTo(L, Y(v)); c.lineTo(R, Y(v)); c.stroke(); c.fillText(fmt(v, 2), L - 6, Y(v)); });
    c.save(); c.translate(12, (T + B) / 2); c.rotate(-Math.PI / 2); c.textAlign = "center"; c.fillText("mm", 0, 0); c.restore();
    c.textAlign = "center"; c.textBaseline = "top";
    for (var s = Math.ceil(t - span); s <= t; s++) if (s % 5 === 0) c.fillText((s - t).toFixed(0) + " s", X(s), B + 6);
    var tr = S.tr, physPE = S.scanner === "7T" ? P.physGain[1] : 0, A = rawField(S.scanner);
    function series(fn, color, dash, width) {
      c.strokeStyle = color; c.lineWidth = width; c.setLineDash(dash); c.beginPath();
      var k0 = Math.floor((t - span) / tr) - 1, k1 = Math.floor(t / tr), first = true;
      c.save(); c.beginPath(); c.rect(L, T - 4, R - L, B - T + 8); c.clip(); c.beginPath();
      for (var k = k0; k <= k1; k++) {
        var tm = (k + 0.5) * tr, v = fn(respVol(k * tr, S.rate, tr, S.sinc));
        if (first) { c.moveTo(X(tm), Y(v)); first = false; } else c.lineTo(X(tm), Y(v));
      }
      c.stroke(); c.restore(); c.setLineDash([]);
    }
    series(function (r) { return P.physGain[2] * r; }, C.blue, [], 1.6);
    series(function (r) { return -S.pol * A * r + physPE * r; }, C.ghost, [5, 4], 1.5);
    series(function (r) { return S.pol * A * r + physPE * r; }, C.accent, [], 2.2);
  }
  function numbers1() {
    var f = S.rate / 60, fac = sincAt(S.tr), A = rawField(S.scanner);
    $("n1Shift").textContent = fmt(A * fac, 3) + " mm";
    var ratio = P.ratio7T * (S.sinc ? RM.sinc(f * HCP_TR["7T"]) / RM.sinc(f * HCP_TR["3T"]) : 1);
    $("n1Ratio").textContent = fmt(ratio, 2) + "\u00d7";
    $("n1Sinc").textContent = fmt(fac, 2);
    $("n1Ppb").textContent = fmt(A / MM_PER_HZ[S.scanner] / LARMOR[S.scanner] * 1000, 1) + " ppb";
    $("n1Nod").textContent = fmt(P.physGain[2], 3) + " mm";
    var names = polNames();
    $("polA").textContent = names[0]; $("polB").textContent = names[1];
    $("legPolA").textContent = names[S.pol > 0 ? 0 : 1]; $("legPolB").textContent = names[S.pol > 0 ? 1 : 0];
    axial.arrowH.style.display = S.scanner === "3T" ? "" : "none";
    axial.arrowV.style.display = S.scanner === "7T" ? "" : "none";
    axial.peLabel.textContent = S.scanner === "3T" ? "phase encoding, left\u2013right" : "";
    $("axialCap").innerHTML = "Axial view from above (left on left). The solid outline shows where realignment places the brain; the dashed outline shows its true position. " +
      (S.scanner === "3T" ? "At 3T the shift runs left\u2013right." : "At 7T it runs front\u2013back, on the same axis as nodding.") + " Shifts drawn &times;300.";
  }

  // ------------------------------------------------------------------
  // 2. BMI and censoring
  // ------------------------------------------------------------------
  var fdMemo = { key: "", out: null };
  function computeFD() {
    var key = [S.scanner, S.tr, S.rate, S.bmi, S.pol, S.jerk, S.method, S.thr[S.method]].join("|");
    if (fdMemo.key === key) return fdMemo.out;
    var run = RM.run({ scanner: S.scanner, tr: S.tr, rateBpm: S.rate, bmi: S.bmi, polarity: S.pol, jerk: S.jerk });
    var adj = RM.adjust(run, S.method), fdv = RM.fd(adj), thr = S.thr[S.method], mask = RM.censor(fdv, thr);
    var rawFd = RM.fd(run.total), rawMask = RM.censor(rawFd, 0.2);
    var fieldMask = RM.censor(RM.fd(RM.adjust(run, "field")), 0.2);
    var pe = run.pe, disp = new Float64Array(run.n), slow = RM.zeroPhase(run.total[pe], run.tr, "lowpass", 0.03);
    for (var k = 0; k < run.n; k++) disp[k] = run.total[pe][k] - slow[k];
    var dispAdj = null;
    if (S.method !== "raw") {
      var slowA = RM.zeroPhase(adj[pe], run.tr, "lowpass", 0.03);
      dispAdj = new Float64Array(run.n);
      for (k = 0; k < run.n; k++) dispAdj[k] = adj[pe][k] - slowA[k];
    }
    var s2 = 0;
    for (k = 0; k < run.n; k++) s2 += run.field[pe][k] * run.field[pe][k];
    fdMemo.key = key;
    fdMemo.out = { run: run, fd: fdv, mask: mask, pct: RM.fraction(mask), rawPct: RM.fraction(rawMask), fieldPct: RM.fraction(fieldMask), mean: RM.mean(fdv),
      fieldRms: Math.sqrt(s2 / run.n), disp: disp, dispAdj: dispAdj, thr: thr, jerkIdx: Math.round(run.n * 0.62) };
    return fdMemo.out;
  }
  function drawFD() {
    var o = computeFD(), cv = $("fdPlot"), g = setup(cv), c = g.c, L = 58, R = g.w - 10, tr = o.run.tr, n = o.run.n;
    var dur = n * tr;
    S.winStart = Math.max(0, Math.min(dur - WINDOW_S, S.winStart));
    var w0 = S.winStart, w1 = w0 + WINDOW_S;
    function X(t) { return L + (t - w0) / WINDOW_S * (R - L); }
    var k0 = Math.max(0, Math.floor(w0 / tr)), k1 = Math.min(n - 1, Math.ceil(w1 / tr));
    // Censored spans across both strips.
    c.fillStyle = "rgba(200,66,59,0.16)";
    for (var k = k0; k <= k1; k++) if (o.mask[k]) c.fillRect(X(k * tr), 10, Math.max(1, X((k + 1) * tr) - X(k * tr)), 262);
    // PE translation strip.
    var T1 = 12, B1 = 104, ym = 0.25;
    function Y1(v) { return (T1 + B1) / 2 - Math.max(-ym, Math.min(ym, v)) / ym * (B1 - T1) / 2; }
    c.strokeStyle = C.grid; c.fillStyle = C.muted; c.textAlign = "right"; c.textBaseline = "middle";
    [-0.2, 0, 0.2].forEach(function (v) { c.beginPath(); c.moveTo(L, Y1(v)); c.lineTo(R, Y1(v)); c.stroke(); c.fillText(fmt(v, 1), L - 6, Y1(v)); });
    c.save(); c.translate(12, (T1 + B1) / 2); c.rotate(-Math.PI / 2); c.textAlign = "center"; c.fillText("PE mm", 0, 0); c.restore();
    function line(arr, Y, color, width) {
      c.strokeStyle = color; c.lineWidth = width; c.beginPath();
      for (var k = k0; k <= k1; k++) { var x = X((k + 0.5) * tr), y = Y(arr[k]); if (k === k0) c.moveTo(x, y); else c.lineTo(x, y); }
      c.stroke();
    }
    line(o.disp, Y1, C.accent, 1.4);
    if (o.dispAdj) line(o.dispAdj, Y1, C.ink, 1.1);
    // FD strip with threshold.
    var T2 = 124, B2 = 270, fmax = S.method === "lowpass" ? 0.06 : 0.6;
    function Y2(v) { return B2 - Math.min(v, fmax) / fmax * (B2 - T2); }
    c.strokeStyle = C.grid; c.lineWidth = 1; c.textAlign = "right";
    var ticks = S.method === "lowpass" ? [0, 0.02, 0.04, 0.06] : [0, 0.2, 0.4, 0.6];
    ticks.forEach(function (v) { c.beginPath(); c.moveTo(L, Y2(v)); c.lineTo(R, Y2(v)); c.stroke(); c.fillStyle = C.muted; c.fillText(fmt(v, 2), L - 6, Y2(v)); });
    c.save(); c.translate(12, (T2 + B2) / 2); c.rotate(-Math.PI / 2); c.textAlign = "center"; c.fillText("FD mm", 0, 0); c.restore();
    line(o.fd, Y2, C.ink, 1.2);
    c.fillStyle = C.ink;
    for (k = k0; k <= k1; k++) if (o.fd[k] > fmax) { var xx = X((k + 0.5) * tr); c.beginPath(); c.moveTo(xx - 4, T2 + 6); c.lineTo(xx + 4, T2 + 6); c.lineTo(xx, T2); c.fill(); }
    c.strokeStyle = C.red; c.lineWidth = 1.4; c.setLineDash([6, 4]);
    c.beginPath(); c.moveTo(L, Y2(o.thr)); c.lineTo(R, Y2(o.thr)); c.stroke(); c.setLineDash([]);
    c.fillStyle = C.red; c.textAlign = "left"; c.textBaseline = "bottom";
    c.fillText((S.method === "lowpass" ? fmt(o.thr, 3) : fmt(o.thr, 2)) + " mm", R - 70, Y2(o.thr) - 3);
    // Time axis.
    c.fillStyle = C.muted; c.textAlign = "center"; c.textBaseline = "top";
    for (var s = Math.ceil(w0 / 30) * 30; s <= w1; s += 30) c.fillText(mmss(s), X(s), B2 + 4);
    // Full-run censoring map.
    var T3 = 294, H3 = 18, colW = (R - L) / n;
    c.fillStyle = C.panel; c.fillRect(L, T3, R - L, H3);
    c.fillStyle = "rgba(200,66,59,0.75)";
    for (k = 0; k < n; k++) if (o.mask[k]) c.fillRect(L + k * colW, T3, Math.max(colW, 0.6), H3);
    c.strokeStyle = C.ink; c.lineWidth = 1.5;
    c.strokeRect(L + w0 / dur * (R - L), T3 - 2, WINDOW_S / dur * (R - L), H3 + 4);
    c.fillStyle = C.muted; c.textAlign = "right"; c.textBaseline = "middle";
    c.fillText("full run", L - 6, T3 + H3 / 2);
    c.textAlign = "left"; c.textBaseline = "top";
    c.fillText("0:00", L, T3 + H3 + 3); c.textAlign = "right"; c.fillText(mmss(dur), R, T3 + H3 + 3);
    drawFD.geom = { L: L, R: R, T3: T3, H3: H3, dur: dur };
    numbers2(o);
  }
  var METHOD_NAMES = { raw: "raw FD", pe_bandstop: "PE band-stop FD", field: "field-removed FD", lowpass: "0.10 Hz low-pass FD" };
  function numbers2(o) {
    $("n2Pct").textContent = Math.round(100 * o.pct) + "%";
    $("n2PctLbl").textContent = "of frames censored by " + METHOD_NAMES[S.method] + " at " + (S.method === "lowpass" ? fmt(o.thr, 3) : fmt(o.thr, 2)) + " mm";
    $("n2Raw").textContent = Math.round(100 * (S.method === "raw" ? o.fieldPct : o.rawPct)) + "%";
    $("n2RawLbl").textContent = S.method === "raw" ? "censored at 0.20 mm once the field is removed" : "censored by raw FD at 0.20 mm";
    $("n2Mean").textContent = fmt(o.mean, 3) + " mm";
    $("n2MeanLbl").textContent = "mean " + METHOD_NAMES[S.method];
    $("n2Field").textContent = fmt(o.fieldRms, 3) + " mm";
    var msg = "", cls = "status";
    if (S.method === "raw") msg = "Raw FD counts the field shift as head motion, so censoring climbs with BMI even when the head is still.";
    else if (S.method === "lowpass") msg = "Low-pass FD is about ten times smaller (HCP median 0.153 \u2192 0.017 mm), so the y-axis and threshold shrink with it. neuroresp keeps the raw comparison at 0.20 mm with --raw-threshold-mm 0.20.";
    else if (S.method === "field") msg = S.scanner === "3T"
      ? "Subtracting breathing-locked PE, roll and yaw with a belt reference removes the field while leaving the physical nod and other movement in FD."
      : "Subtracting the breathing-locked AP shift with a belt reference removes the field while leaving other head movement in FD.";
    else {
      var nyq = 1 / (2 * S.tr), f = S.rate / 60;
      if (f > nyq) msg = "At TR " + fmt(S.tr, 2) + " s, " + fmt(S.rate, 1) + " breaths/min aliases below Nyquist to " + fmt(bpm(RM.aliasHz(f, S.tr)), 1) + "/min, so a fixed 0.15\u20130.50 Hz PE notch misses the folded wave.";
      else if (0.50 >= nyq) msg = "Band-stopping only the PE axis (capped below the " + fmt(nyq, 2) + " Hz Nyquist limit at TR " + fmt(S.tr, 2) + " s) leaves non-PE axes untouched, though breathing approaches the Nyquist ceiling.";
      else msg = "Band-stopping only the PE axis (0.15\u20130.50 Hz) removes the field without a belt and leaves every other axis untouched.";
    }
    if (S.jerk) {
      var j = o.jerkIdx, hit = o.mask[j] || o.mask[Math.min(o.run.n - 1, j + 1)];
      msg += hit ? " The head jerk at " + mmss(j * o.run.tr) + " is still censored." : " The head jerk at " + mmss(j * o.run.tr) + " slips under this threshold.";
      cls += hit ? " ok" : " warn";
    }
    if (S.scanner !== "3T" || Math.abs(S.tr - 0.72) > 1e-6) msg += " Censoring rates are calibrated to HCP 3T at TR 0.72 s; this setting reuses that head motion with " + S.scanner + " geometry at TR " + fmt(S.tr, 2) + " s.";
    var st = $("fdStatus"); st.textContent = msg; st.className = cls;
  }

  // ------------------------------------------------------------------
  // 3. Nyquist explorer
  // ------------------------------------------------------------------
  var nyqMemo = {};
  function breath3() {
    var key = S.rate.toFixed(1);
    if (!nyqMemo[key]) nyqMemo[key] = RM.breathing(150, 50, S.rate, 3, 0.35);
    return nyqMemo[key];
  }
  function drawNyq() {
    var sig = breath3(), fs = 50, tr = S.tr, nVol = Math.floor(140 / tr), vol = RM.sampleVolumes(sig, fs, tr, nVol, S.sinc);
    var cv = $("nyqPlot"), g = setup(cv), c = g.c, L = 16, R = g.w - 10, T = 26, B = g.h - 26, span = 40, ym = 2.6;
    function X(t) { return L + t / span * (R - L); }
    function Y(v) { return (T + B) / 2 - Math.max(-ym, Math.min(ym, v)) / ym * (B - T) / 2; }
    c.strokeStyle = C.grid; c.beginPath(); c.moveTo(L, Y(0)); c.lineTo(R, Y(0)); c.stroke();
    c.fillStyle = C.muted; c.textAlign = "center"; c.textBaseline = "top";
    for (var s = 0; s <= span; s += 5) c.fillText(s + " s", X(s), B + 6);
    c.strokeStyle = C.blue; c.lineWidth = 1.3; c.globalAlpha = 0.75; c.beginPath();
    for (var i = 0; i <= span * fs; i++) { var x = X(i / fs), y = Y(sig[i]); if (i === 0) c.moveTo(x, y); else c.lineTo(x, y); }
    c.stroke(); c.globalAlpha = 1;
    var kmax = Math.floor(span / tr);
    c.strokeStyle = C.accent; c.lineWidth = 2; c.beginPath();
    for (var k = 0; k < kmax; k++) { var xk = X((k + 0.5) * tr), yk = Y(vol[k]); if (k === 0) c.moveTo(xk, yk); else c.lineTo(xk, yk); }
    c.stroke();
    c.fillStyle = C.accent;
    for (k = 0; k < kmax; k++) { c.beginPath(); c.arc(X((k + 0.5) * tr), Y(vol[k]), 3.2, 0, 2 * Math.PI); c.fill(); }
    // Peak detection on the volume samples (local maxima above the run mean).
    var peaks = [];
    for (k = 1; k < nVol - 1; k++) if (vol[k] > 0.2 && vol[k] > vol[k - 1] && vol[k] >= vol[k + 1]) {
      if (peaks.length && (k - peaks[peaks.length - 1]) * tr < 1.2) { if (vol[k] > vol[peaks[peaks.length - 1]]) peaks[peaks.length - 1] = k; }
      else peaks.push(k);
    }
    c.fillStyle = C.accent;
    peaks.forEach(function (p) { if (p < kmax) { var xp = X((p + 0.5) * tr), yp = Y(vol[p]) - 9; c.beginPath(); c.moveTo(xp - 5, yp - 7); c.lineTo(xp + 5, yp - 7); c.lineTo(xp, yp); c.fill(); } });
    var detected = peaks.length > 1 ? (peaks.length - 1) / ((peaks[peaks.length - 1] - peaks[0]) * tr) * 60 : 0;
    var nyqHz = 1 / (2 * tr), f = S.rate / 60, alias = bpm(RM.aliasHz(f, tr));
    $("n3Nyq").textContent = fmt(bpm(nyqHz), 1) + "/min";
    $("n3True").textContent = fmt(S.rate, 1) + "/min";
    $("n3Alias").textContent = fmt(alias, 1) + "/min";
    $("n3Peaks").textContent = detected ? fmt(detected, 1) + "/min" : "none";
    var st = $("nyqStatus"), ratio = f / nyqHz;
    if (ratio < 0.85) { st.className = "status ok"; st.textContent = "Resolved: each breath spans " + fmt(1 / (f * tr), 1) + " volumes, and peak detection on the samples recovers the breathing rate."; }
    else if (ratio <= 1) { st.className = "status warn"; st.textContent = "Close to Nyquist: barely two volumes per breath, so peaks start to merge or vanish."; }
    else { st.className = "status warn"; st.textContent = "Aliased: " + fmt(S.rate, 1) + " breaths/min folds to " + fmt(alias, 1) + "/min. Filters on the 0.15\u20130.50 Hz band no longer reach it; recover breathing from slice stacks with neuroresp extract."; }
  }

  // ------------------------------------------------------------------
  // 4. CLI export
  // ------------------------------------------------------------------
  var FILES = { fmriprep: "sub-01_task-rest_desc-confounds_timeseries.tsv", hcp: "Movement_Regressors.txt",
    afni_1d: "dfile_rall.1D", spm: "rp_sub-01_task-rest_bold.txt" };
  function cliText() {
    var file = FILES[S.fmt], tr = String(+S.tr.toFixed(3)), pe = peAxis(), lines = [], f = S.rate / 60, nyq = 1 / (2 * S.tr);
    if (tr.indexOf(".") < 0) tr += ".0";
    var geom = S.scanner === "3T" ? "# HCP 3T-style LR/RL scan: phase encoding on x (--pe-axis 0)" : "# HCP 7T-style AP/PA scan: phase encoding on y (--pe-axis 1)";
    if (S.cmd === "track") {
      if (f > nyq * 0.95) {
        lines.push("# At TR = " + fmt(S.tr, 2) + " s the Nyquist limit is " + fmt(bpm(nyq), 1) + " breaths/min, so " + fmt(S.rate, 1) +
          " breaths/min folds to " + fmt(bpm(RM.aliasHz(f, S.tr)), 1) + ".");
        lines.push("# Motion parameters cannot track this breathing; recover it from slice stacks instead:");
        lines.push("neuroresp extract sub-01_task-rest_bold.nii.gz \\");
        lines.push("  --out derivatives/neuroresp/sub-01/rest");
        return lines.join("\n");
      }
      lines.push(geom);
      lines.push("neuroresp motion track " + file + " --format " + S.fmt + " \\");
      lines.push("  --tr " + tr + " --pe-axis " + pe + " \\");
      lines.push("  --out derivatives/neuroresp/sub-01/motion_track");
      return lines.join("\n");
    }
    var thr = S.thr[S.cmethod], m = S.cmethod, opts;
    if (m === "lowpass") opts = "--method lowpass --threshold-mm " + fmt(thr, 3).replace(/0+$/, "").replace(/\.$/, "") + " --raw-threshold-mm 0.20";
    else if (m === "pe_bandstop") {
      if (f > nyq * 0.95) {
        lines.push("# Warning: at TR = " + fmt(S.tr, 2) + " s (Nyquist " + fmt(bpm(nyq), 1) + " breaths/min), " + fmt(S.rate, 1) + " breaths/min aliases below a fixed respiratory notch.");
        lines.push("# Use --method lowpass (rescaled threshold) or recover sub-TR breathing with neuroresp extract.");
        opts = "--method lowpass --threshold-mm " + fmt(S.thr.lowpass, 3).replace(/0+$/, "").replace(/\.$/, "") + " --raw-threshold-mm 0.20";
      } else if (0.50 >= nyq) {
        var hiBand = fmt(Math.max(0.18, Math.floor(nyq * 0.92 * 100) / 100), 2);
        lines.push("# Upper notch edge capped below the " + fmt(nyq, 2) + " Hz Nyquist limit at TR = " + fmt(S.tr, 2) + " s:");
        opts = "--method pe_bandstop --pe-axis " + pe + " --band-hz 0.15 " + hiBand + " --threshold-mm " + fmt(thr, 2);
      } else {
        opts = "--method pe_bandstop --pe-axis " + pe + " --threshold-mm " + fmt(thr, 2);
      }
    } else opts = "--method field --reference derivatives/neuroresp/sub-01/belt/respiration.csv \\\n  --field-axes " + (S.scanner === "3T" ? "0 4 5" : "1") + " --threshold-mm " + fmt(thr, 2);
    lines.push(geom);
    lines.push("neuroresp motion decensor " + file + " --format " + S.fmt + " --tr " + tr + " \\");
    lines.push("  " + opts + " \\");
    lines.push("  --out derivatives/neuroresp/sub-01/motion_fd");
    return lines.join("\n");
  }
  var CLI_NOTES = {
    lowpass: "Six-axis 0.10 Hz low-pass suits ICA-denoised resting connectivity with 24-parameter motion regression; in HCP it gave the fewest exclusions and the weakest BMI dependence.",
    pe_bandstop: "PE band-stop needs no belt and leaves non-PE movement intact, which suits task fMRI and pipelines without ICA denoising.",
    field: "Field removal fits breathing-locked variance on the field axes against a belt or other respiratory reference (3T: x, roll and yaw; 7T: y only, because pitch mixes strongly with physical nodding)."
  };
  function renderCLI() {
    $("cliCode").textContent = cliText();
    $("methodBox").style.display = S.cmd === "decensor" ? "" : "none";
    $("cliNote").textContent = S.cmd === "track"
      ? "track reads breath timing, phase and resting rate from the PE translation, which works when the TR samples breathing well above Nyquist (TR \u2264 0.8 s for most adults)."
      : CLI_NOTES[S.cmethod];
  }

  // ------------------------------------------------------------------
  // Controls
  // ------------------------------------------------------------------
  function thrToSlider(m, v) { var r = THR_RANGE[m]; return (v - r[0]) / (r[1] - r[0]); }
  function sliderToThr(m, u) { var r = THR_RANGE[m], v = r[0] + u * (r[1] - r[0]); return m === "lowpass" ? Math.round(v * 1000) / 1000 : Math.round(v * 100) / 100; }
  function syncControls() {
    all("[data-scanner]").forEach(function (b) { b.classList.toggle("active", b.dataset.scanner === S.scanner); });
    all("[data-pol]").forEach(function (b) { b.classList.toggle("active", +b.dataset.pol === S.pol); });
    all("[data-method]").forEach(function (b) { b.classList.toggle("active", b.dataset.method === S.method); });
    all("[data-tr]").forEach(function (b) { b.classList.toggle("active", Math.abs(+b.dataset.tr - S.tr) < 1e-6); });
    all("[data-cmd]").forEach(function (b) { b.classList.toggle("active", b.dataset.cmd === S.cmd); });
    all("[data-cmethod]").forEach(function (b) { b.classList.toggle("active", b.dataset.cmethod === S.cmethod); });
    $("sincToggle").checked = S.sinc;
    $("rate1").value = S.rate; $("rate3").value = S.rate;
    $("rate1Val").textContent = $("rate3Val").textContent = fmt(S.rate, 1) + " breaths/min";
    $("bmi").value = S.bmi; $("bmiVal").textContent = fmt(S.bmi, 1) + " kg/m\u00b2";
    $("thr").value = thrToSlider(S.method, S.thr[S.method]);
    $("thrVal").textContent = (S.method === "lowpass" ? fmt(S.thr.lowpass, 3) : fmt(S.thr[S.method], 2)) + " mm";
    $("tr").value = S.tr; $("trVal").textContent = fmt(S.tr, 2) + " s";
    $("jerk").checked = S.jerk; $("fmt").value = S.fmt;
  }
  function render() { syncControls(); numbers1(); drawFD(); drawNyq(); renderCLI(); }

  function bind() {
    all("[data-scanner]").forEach(function (b) { b.addEventListener("click", function () { S.scanner = b.dataset.scanner; S.tr = HCP_TR[S.scanner]; render(); }); });
    all("[data-pol]").forEach(function (b) { b.addEventListener("click", function () { S.pol = +b.dataset.pol; render(); }); });
    all("[data-method]").forEach(function (b) { b.addEventListener("click", function () { S.method = b.dataset.method; if (S.method !== "raw") S.cmethod = S.method; render(); }); });
    all("[data-tr]").forEach(function (b) { b.addEventListener("click", function () { S.tr = +b.dataset.tr; render(); }); });
    all("[data-cmd]").forEach(function (b) { b.addEventListener("click", function () { S.cmd = b.dataset.cmd; render(); }); });
    all("[data-cmethod]").forEach(function (b) { b.addEventListener("click", function () { S.cmethod = b.dataset.cmethod; render(); }); });
    $("sincToggle").addEventListener("change", function () { S.sinc = this.checked; render(); });
    ["rate1", "rate3"].forEach(function (id) { $(id).addEventListener("input", function () { S.rate = +this.value; render(); }); });
    $("bmi").addEventListener("input", function () { S.bmi = +this.value; render(); });
    $("thr").addEventListener("input", function () { S.thr[S.method] = sliderToThr(S.method, +this.value); render(); });
    $("tr").addEventListener("input", function () { S.tr = +this.value; render(); });
    $("jerk").addEventListener("change", function () { S.jerk = this.checked; render(); });
    $("fmt").addEventListener("change", function () { S.fmt = this.value; render(); });
    $("fdPlot").addEventListener("click", function (ev) {
      var gm = drawFD.geom, rect = this.getBoundingClientRect(), x = ev.clientX - rect.left, y = ev.clientY - rect.top;
      if (!gm || y < gm.T3 - 8 || y > gm.T3 + gm.H3 + 8 || x < gm.L || x > gm.R) return;
      S.winStart = (x - gm.L) / (gm.R - gm.L) * gm.dur - WINDOW_S / 2;
      drawFD();
    });
    $("copyCli").addEventListener("click", function () {
      var text = cliText(), status = $("copyStatus");
      function done(ok) { status.textContent = ok ? "Copied" : "Select the text below to copy"; setTimeout(function () { status.textContent = ""; }, 2000); }
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(function () { done(true); }, function () { done(false); });
      else done(false);
    });
    var pending = null;
    window.addEventListener("resize", function () { clearTimeout(pending); pending = setTimeout(function () { drawFD(); drawNyq(); }, 120); });
  }

  function frame(ms) {
    var t = ms / 1000;
    drawViews(t);
    drawTrace1(t);
    requestAnimationFrame(frame);
  }

  all("canvas").forEach(function (cv) { cv.dataset.h = cv.getAttribute("height"); });
  buildAxial();
  buildSagittal();
  bind();
  render();
  requestAnimationFrame(frame);
})();
