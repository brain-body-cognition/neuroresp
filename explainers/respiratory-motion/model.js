/* Respiratory motion model for the neuroresp explainer.
 * Calibrated to the HCP 3T/7T results in Lindsay (2026, SL-601):
 * field PE shift 0.0375 mm per reference SD at 3T (median BMI), BMI slope from
 * beta = 0.74 on log field amplitude, physical breathing gains z 0.018 mm,
 * pitch -0.0126 deg (-0.011 mm arc at 50 mm), y 0.004 mm, and 7T/3T displacement
 * ratio 1.54 before
 * within-volume averaging. Filters follow neuroresp.motion: 4th-order
 * Butterworth applied forwards and backwards (|H|^2), Power FD with a 50 mm
 * head radius, and censoring of one frame before and two after each flag.
 */
(function (root) {
  "use strict";

  var P = {
    fieldGain3T: 0.0402,      // mm of PE shift per respiratory SD before within-volume averaging
                              // (0.0375 mm observed at TR = 0.72 s, 17 breaths/min; 3.1 ppb)
    bmiRef: 26.0,
    fieldBmiSlope: 0.070,     // log-amplitude per BMI unit (beta 0.74 x SD(log amp) 0.48 / SD(BMI) 5.1)
    physBmiSlope: 0.030,
    noiseBmiSlope: 0.0096,
    rollPerX: 0.160,          // deg of field-locked roll per mm of field PE shift (3T; 2.8 mrad/mm)
    yawPerX: -0.086,          // deg of field-locked yaw per mm of field PE shift (3T; -1.5 mrad/mm)
    pitchPerY7T: -0.109,      // deg of field-locked pitch per mm of field PE shift (7T; -1.9 mrad/mm)
    physGain: [0.0, 0.0039, 0.0177, -0.0126, 0.0, 0.0],  // x y z (mm) pitch roll yaw (deg; 0.011 mm arc at 50 mm)
    ratio7T: 1.54,            // 7T/3T PE displacement per unit field, before averaging
    // Belt-unpredicted head motion per axis (mm or deg): white jitter, motion inside the
    // 0.15-0.50 Hz breathing band that the belt does not predict, and slow drift.
    axisSd: [1.0, 1.0, 1.2, 1.0, 0.7, 0.7],
    whiteScale: 0.0116,
    bandScale: 0.0183,
    driftScale: 0.0566,
    driftPhi: 0.985,
    jumpRate: 0.0144,         // small isolated movements per frame
    jumpSd: 0.173,
    runSeconds: 864           // one HCP resting run (1200 volumes at TR = 0.72 s)
  };

  function rng(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(rand) {
    var u = 1 - rand(), v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  function sinc(x) { return x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x); }

  // Breath-by-breath respiratory reference at fs Hz with unit RMS: rate and depth wander
  // slowly, inspiration is quicker than expiration, and occasional sighs double depth.
  function breathing(seconds, fs, rateBpm, seed, variability) {
    var n = Math.round(seconds * fs), rand = rng(seed), out = new Float64Array(n);
    var vary = variability === undefined ? 1 : variability;
    var phase = 0, f0 = rateBpm / 60, slowF = 0, slowA = 0, depth = 1, nextSigh = 60 + 90 * rand();
    var sighLeft = 0, alpha = 1 / (fs * 20);
    for (var i = 0; i < n; i++) {
      slowF += alpha * (-slowF) + Math.sqrt(2 * alpha) * 0.07 * vary * gauss(rand);
      slowA += alpha * (-slowA) + Math.sqrt(2 * alpha) * 0.22 * vary * gauss(rand);
      var prev = phase;
      phase += 2 * Math.PI * f0 * (1 + slowF) / fs;
      if (Math.floor(phase / (2 * Math.PI)) > Math.floor(prev / (2 * Math.PI))) {
        depth = Math.max(0.35, 1 + slowA);
        if (vary > 0 && i / fs > nextSigh) { sighLeft = 1; nextSigh = i / fs + 80 + 120 * rand(); }
        else if (sighLeft > 0) sighLeft--;
        if (sighLeft === 1) depth *= 2.1;
      }
      var ph = phase % (2 * Math.PI);
      // Asymmetric breath: second harmonic skews the cycle toward a faster inhale.
      out[i] = depth * (Math.sin(ph) + 0.22 * Math.sin(2 * ph - 0.6));
    }
    var m = 0, s = 0;
    for (i = 0; i < n; i++) m += out[i];
    m /= n;
    for (i = 0; i < n; i++) { out[i] -= m; s += out[i] * out[i]; }
    s = Math.sqrt(s / n);
    for (i = 0; i < n; i++) out[i] /= s;
    return out;
  }

  // One value per volume: the mean over each TR (uniform within-volume weighting, which
  // attenuates breathing by sinc(f TR)) or the instantaneous value at the volume midpoint.
  function sampleVolumes(sig, fs, tr, nVol, average) {
    var out = new Float64Array(nVol), w = tr * fs;
    for (var k = 0; k < nVol; k++) {
      if (!average) { out[k] = sig[Math.min(sig.length - 1, Math.round((k + 0.5) * w))]; continue; }
      var a = Math.round(k * w), b = Math.max(a + 1, Math.round((k + 1) * w)), s = 0;
      for (var i = a; i < b; i++) s += sig[Math.min(sig.length - 1, i)];
      out[k] = s / (b - a);
    }
    return out;
  }

  // ---- FFT-domain zero-phase Butterworth (matches sosfiltfilt magnitude |H|^2) ----
  function fft(re, im, inverse) {
    var n = re.length, i, j = 0, k, len;
    for (i = 1; i < n; i++) {
      var bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { var t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (len = 2; len <= n; len <<= 1) {
      var ang = 2 * Math.PI / len * (inverse ? 1 : -1), wr = Math.cos(ang), wi = Math.sin(ang);
      for (i = 0; i < n; i += len) {
        var cr = 1, ci = 0;
        for (k = 0; k < len / 2; k++) {
          var ar = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci;
          var ai = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
          re[i + k + len / 2] = re[i + k] - ar; im[i + k + len / 2] = im[i + k] - ai;
          re[i + k] += ar; im[i + k] += ai;
          var nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
        }
      }
    }
    if (inverse) for (i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
  }
  function warp(f, tr) { return Math.tan(Math.PI * Math.min(f * tr, 0.4999)) / (Math.PI * tr); }
  function filterGain(f, tr, kind, band) {
    var w = warp(f, tr), x;
    if (kind === "lowpass") { x = w / warp(band, tr); return 1 / (1 + Math.pow(x, 8)); }
    // Band-stop prototype mapping: x = BW w / |w0^2 - w^2|, zero gain at the centre.
    var nyqCap = 0.48 / tr;
    if (band[0] >= nyqCap) return 1;
    var lo = warp(band[0], tr), hi = warp(Math.min(band[1], nyqCap), tr), f0sq = lo * hi;
    if (Math.abs(f0sq - w * w) < 1e-12) return 0;
    x = (hi - lo) * w / Math.abs(f0sq - w * w);
    return 1 / (1 + Math.pow(x, 8));
  }
  function zeroPhase(x, tr, kind, band) {
    var n = x.length, pad = Math.min(n - 1, 200), m = 1;
    while (m < n + 2 * pad) m <<= 1;
    var re = new Float64Array(m), im = new Float64Array(m), i;
    for (i = 0; i < m; i++) {
      var j = i - pad;
      if (j < 0) j = -j;                          // mirror padding at the start
      if (j >= n) j = 2 * (n - 1) - j;            // and at the end
      j = Math.max(0, Math.min(n - 1, j));
      re[i] = x[j];
    }
    fft(re, im, false);
    for (i = 0; i < m; i++) {
      var f = (i <= m / 2 ? i : m - i) / (m * tr), g = filterGain(f, tr, kind, band);
      re[i] *= g; im[i] *= g;
    }
    fft(re, im, true);
    return re.slice(pad, pad + n);
  }

  function fd(P6) {
    var n = P6[0].length, out = new Float64Array(n), rad = 50 * Math.PI / 180;
    for (var k = 1; k < n; k++) {
      var s = 0;
      for (var a = 0; a < 6; a++) s += Math.abs(P6[a][k] - P6[a][k - 1]) * (a < 3 ? 1 : rad);
      out[k] = s;
    }
    return out;
  }
  function censor(fdv, thr) {
    var n = fdv.length, mask = new Uint8Array(n);
    for (var k = 0; k < n; k++) if (fdv[k] > thr) for (var j = Math.max(0, k - 1); j <= Math.min(n - 1, k + 2); j++) mask[j] = 1;
    return mask;
  }
  function mean(a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i]; return s / a.length; }
  function fraction(mask) { var s = 0; for (var i = 0; i < mask.length; i++) s += mask[i]; return s / mask.length; }

  // Unit components for one scanner, TR and breathing rate (cached; BMI only rescales them).
  var cache = {};
  function components(scanner, tr, rateBpm) {
    var key = scanner + "|" + tr.toFixed(3) + "|" + rateBpm.toFixed(1);
    if (cache[key]) return cache[key];
    var fs = 50, nVol = Math.round(P.runSeconds / tr);
    var ref = breathing(P.runSeconds + 2 * tr, fs, rateBpm, 11, 1);
    var refVol = sampleVolumes(ref, fs, tr, nVol, true);
    var rand = rng(scanner === "7T" ? 23 : 7), white = [], band = [], drift = [], jumps = [], a, k;
    for (a = 0; a < 6; a++) {
      var w = new Float64Array(nVol), g = new Float64Array(nVol), d = new Float64Array(nVol), dd = 0;
      for (k = 0; k < nVol; k++) {
        w[k] = gauss(rand);
        g[k] = gauss(rand);
        dd = P.driftPhi * dd + Math.sqrt(1 - P.driftPhi * P.driftPhi) * gauss(rand);
        d[k] = dd;
      }
      var stop = zeroPhase(g, tr, "bandstop", [0.15, 0.5]), s = 0;
      for (k = 0; k < nVol; k++) { g[k] -= stop[k]; s += g[k] * g[k]; }
      s = Math.sqrt(s / nVol) || 1;
      for (k = 0; k < nVol; k++) g[k] /= s;
      white.push(w); band.push(g); drift.push(d); jumps.push(new Float64Array(nVol));
    }
    // Isolated small head movements: a lasting shift over one frame on a random axis.
    for (k = 1; k < nVol; k++) if (rand() < P.jumpRate * tr / 0.72) {
      a = Math.floor(rand() * 6);
      var step = gauss(rand) * (a < 3 ? 1 : 0.8);
      for (var j = k; j < nVol; j++) jumps[a][j] += step;
    }
    var out = { tr: tr, nVol: nVol, ref: refVol, white: white, band: band, drift: drift, jumps: jumps };
    cache[key] = out;
    return out;
  }

  // Assemble a six-parameter run (x y z mm; pitch roll yaw deg).
  function run(opts) {
    var scanner = opts.scanner, tr = opts.tr, pol = opts.polarity, bmi = opts.bmi;
    var c = components(scanner, tr, opts.rateBpm);
    var fieldAmp = P.fieldGain3T * Math.exp(P.fieldBmiSlope * (bmi - P.bmiRef));
    if (scanner === "7T") fieldAmp *= P.ratio7T;
    var physScale = Math.exp(P.physBmiSlope * (bmi - P.bmiRef));
    var noiseScale = Math.exp(P.noiseBmiSlope * (bmi - P.bmiRef));
    var pe = scanner === "3T" ? 0 : 1, n = c.nVol, field = [], phys = [], noise = [], jerk = [], a, k;
    for (a = 0; a < 6; a++) { field.push(new Float64Array(n)); phys.push(new Float64Array(n)); noise.push(new Float64Array(n)); jerk.push(new Float64Array(n)); }
    for (k = 0; k < n; k++) {
      var shift = pol * fieldAmp * c.ref[k];
      field[pe][k] = shift;
      if (scanner === "3T") { field[4][k] = P.rollPerX * shift; field[5][k] = P.yawPerX * shift; }
      else field[3][k] = P.pitchPerY7T * shift;
      for (a = 0; a < 6; a++) {
        phys[a][k] = P.physGain[a] * physScale * c.ref[k];
        noise[a][k] = noiseScale * P.axisSd[a] * (P.whiteScale * c.white[a][k] + P.bandScale * c.band[a][k] +
          P.driftScale * c.drift[a][k]) + P.jumpSd * c.jumps[a][k];
      }
    }
    if (opts.jerk) {
      var j0 = Math.round(n * 0.62);
      for (k = j0; k < n; k++) { jerk[1][k] += 0.55; jerk[3][k] += 0.35; }
      for (k = j0 + 1; k < n; k++) jerk[1][k] -= 0.2 * (1 - Math.exp(-(k - j0) / 4));
    }
    var total = [];
    for (a = 0; a < 6; a++) {
      var col = new Float64Array(n);
      for (k = 0; k < n; k++) col[k] = field[a][k] + phys[a][k] + noise[a][k] + jerk[a][k];
      total.push(col);
    }
    return { tr: tr, n: n, pe: pe, field: field, phys: phys, noise: noise, jerk: jerk, total: total, fieldAmp: fieldAmp };
  }

  // Adjusted parameters for each decensor method.
  function adjust(r, method) {
    var a, out = [];
    if (method === "raw") return r.total;
    if (method === "field") {
      for (a = 0; a < 6; a++) {
        var col = new Float64Array(r.n);
        for (var k = 0; k < r.n; k++) col[k] = r.total[a][k] - r.field[a][k];
        out.push(col);
      }
      return out;
    }
    if (method === "pe_bandstop") {
      for (a = 0; a < 6; a++) out.push(a === r.pe ? zeroPhase(r.total[a], r.tr, "bandstop", [0.15, 0.5]) : r.total[a]);
      return out;
    }
    if (method === "lowpass") {
      for (a = 0; a < 6; a++) out.push(zeroPhase(r.total[a], r.tr, "lowpass", 0.10));
      return out;
    }
    if (method === "bandstop") {
      for (a = 0; a < 6; a++) out.push(zeroPhase(r.total[a], r.tr, "bandstop", [0.15, 0.5]));
      return out;
    }
    throw new Error("unknown method " + method);
  }

  // Folded (apparent) frequency of a sinusoid sampled every TR.
  function aliasHz(f, tr) {
    var fs = 1 / tr, k = Math.round(f / fs);
    return Math.abs(f - k * fs);
  }

  var api = { P: P, rng: rng, gauss: gauss, sinc: sinc, breathing: breathing, sampleVolumes: sampleVolumes,
    zeroPhase: zeroPhase, fd: fd, censor: censor, mean: mean, fraction: fraction, run: run, adjust: adjust,
    aliasHz: aliasHz, components: components, clearCache: function () { cache = {}; } };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.RespMotion = api;
})(this);
