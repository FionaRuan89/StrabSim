/* L1 仿真器求解核心的 JavaScript 移植（只用于可移植评估器 / 查看器）。
 * 与 sim/fast.py（冻结模型 L1）逐函数对应，数值一致性由 tests/test_viz.py::test_l1_js_matches_python 检查。
 * 参数打包同 sim.fast.pack_eye：
 *   G (6 × 14)：[origin(3), pulley(3), insertion(3), lam, l_opt, l_tendon, act_gain, pulley_k]（米）
 *   S (12)    ：[radius, rk, ra, re0, act0, rw, e_max, kp_g, k3_g, beta0, tonic_verg, passive_scale]
 * 病人 P = {GR, SR, GL, SL, GRn, SRn, GLn, SLn, ratio: {R: {IO, SO}, L: {IO, SO}}}。
 * 手术算子同 sim/surgery.py：后徙 = 止点沿止点–滑轮大圆向滑轮转 d / R；截除 = 肌腱缩短 d；切除 / 断腱 = 总张力 × 保留比例。
 */
var L1 = (function () {
  "use strict";
  var MUSCLES = ["LR", "MR", "SR", "IR", "SO", "IO"];
  var G2N = 9.80665e-3, DEG = 180 / Math.PI, RAD = Math.PI / 180;
  var CMD_MAX = 80 * RAD;
  var START_SCALES = [1.0, 1.3, 1.7, 2.2];
  var START_OFFSETS = [[0.1, 0.0], [-0.1, 0.0], [0.0, 0.1], [0.0, -0.1]];
  var START_COMP_SCALES = [0.6, 1.4, 1.8, 2.2];
  var START_GRID = [];
  [-60, -30, 0, 30, 60].forEach(function (a) { [-60, -30, 0, 30, 60].forEach(function (b) { START_GRID.push([a * RAD, b * RAD]); }); });
  var N_START = START_SCALES.length + START_OFFSETS.length + 2 * START_COMP_SCALES.length + START_GRID.length;
  var PAIRS = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, -1], [0, 0, 1]];

  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function norm(a) { return Math.sqrt(dot(a, a)); }
  function matvec(m, v) { return [m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2], m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2], m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]]; }
  function matmul(a, b) {
    var c = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (var i = 0; i < 3; i++) for (var j = 0; j < 3; j++) c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
    return c;
  }
  function transpose(a) { return [[a[0][0], a[1][0], a[2][0]], [a[0][1], a[1][1], a[2][1]], [a[0][2], a[1][2], a[2][2]]]; }
  function maxabs(v) {               // 同 np.abs(v).max()：含 NaN 时为 NaN
    var m = 0;
    for (var i = 0; i < v.length; i++) { var x = Math.abs(v[i]); if (x !== x) return NaN; if (x > m) m = x; }
    return m;
  }
  function det3(m) {
    return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  }
  function solve3(m, b) {           // 部分主元高斯消元（与 LAPACK gesv 同为 LU，舍入差异在 1e-15 量级）
    var a = [m[0].concat([b[0]]), m[1].concat([b[1]]), m[2].concat([b[2]])];
    for (var c = 0; c < 3; c++) {
      var p = c;
      for (var r = c + 1; r < 3; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
      var t = a[c]; a[c] = a[p]; a[p] = t;
      for (r = c + 1; r < 3; r++) { var f = a[r][c] / a[c][c]; for (var k = c; k < 4; k++) a[r][k] -= f * a[c][k]; }
    }
    var x = [0, 0, 0];
    for (r = 2; r >= 0; r--) { var s = a[r][3]; for (k = r + 1; k < 3; k++) s -= a[r][k] * x[k]; x[r] = s / a[r][r]; }
    return x;
  }

  function rotmat(th) {
    var a = Math.sqrt(th[0] * th[0] + th[1] * th[1] + th[2] * th[2]);
    var x, y, z, s, c;
    if (a < 1e-12) {
      return [[1, -th[2], th[1]], [th[2], 1, -th[0]], [-th[1], th[0], 1]];
    }
    x = th[0] / a; y = th[1] / a; z = th[2] / a;
    var k = [[0, -z, y], [z, 0, -x], [-y, x, 0]], kk = matmul(k, k);
    s = Math.sin(a); c = 1 - Math.cos(a);
    var out = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    for (var i = 0; i < 3; i++) for (var j = 0; j < 3; j++) out[i][j] += s * k[i][j] + c * kk[i][j];
    return out;
  }

  function paths(G, S, th) {
    var r = S[0], rm = rotmat(th), length = new Array(6), arm = new Array(6);
    for (var i = 0; i < 6; i++) {
      var g = G[i], o = [g[0], g[1], g[2]], pu = [g[3], g[4], g[5]];
      if (g[13] !== 0) pu = matvec(rotmat([g[13] * th[0], g[13] * th[1], g[13] * th[2]]), pu);
      var ins = matvec(rm, [g[6], g[7], g[8]]);
      var d = [ins[0] - pu[0], ins[1] - pu[1], ins[2] - pu[2]];
      var t = -dot(pu, d) / dot(d, d);
      t = Math.min(Math.max(t, 0), 1);
      var cpt = [pu[0] + t * d[0], pu[1] + t * d[1], pu[2] + t * d[2]];
      var wrapped = norm(cpt) < r * (1 - 1e-9);
      var seg0 = norm([pu[0] - o[0], pu[1] - o[1], pu[2] - o[2]]);
      var app;
      if (wrapped) {
        var p = norm(pu), e1 = [pu[0] / p, pu[1] / p, pu[2] / p];
        var n = cross(pu, ins), nn = norm(n); n = [n[0] / nn, n[1] / nn, n[2] / nn];
        var e2 = cross(n, e1), ca = r / p, sa = Math.sqrt(1 - ca * ca);
        var tp = [r * (ca * e1[0] + sa * e2[0]), r * (ca * e1[1] + sa * e2[1]), r * (ca * e1[2] + sa * e2[2])];
        var cosang = dot(tp, ins) / (r * r);
        cosang = Math.min(Math.max(cosang, -1), 1);
        length[i] = seg0 + p * sa + r * Math.acos(cosang);
        app = tp;
      } else {
        length[i] = seg0 + norm(d);
        app = ins;
      }
      var u = [pu[0] - app[0], pu[1] - app[1], pu[2] - app[2]], un = norm(u);
      u = [u[0] / un, u[1] / un, u[2] / un];
      arm[i] = cross(app, u);
    }
    return [length, arm];
  }

  function rob(rk, ra, z) { return 0.5 * rk * (z + Math.sqrt(z * z + ra * ra)); }

  function torque(G, S, th, e) {
    var pa = paths(G, S, th), length = pa[0], arm = pa[1], out = [0, 0, 0];
    for (var i = 0; i < 6; i++) {
      var g = G[i];
      var x = ((length[i] - g[11]) / g[10] - 1) * 100;
      var ft = rob(S[1], S[2], x + e[i]), fp = rob(S[1], S[2], x + S[3]);
      var f = g[9] * (S[11] * fp + g[12] * (ft - fp)) * G2N;
      for (var k = 0; k < 3; k++) out[k] += f * arm[i][k];
    }
    var a = Math.sqrt(th[0] * th[0] + th[1] * th[1] + th[2] * th[2]);
    var b = a * DEG, mag = (S[7] * b + S[8] * b * b * b) * G2N * S[0];
    if (a > 1e-15) for (k = 0; k < 3; k++) out[k] -= mag * th[k] / a;
    out[1] -= S[7] * S[9] * G2N * S[0];
    return out;
  }

  function innervation(S, u) {
    var hw = S[4] + S[5], out = new Array(6);
    for (var i = 0; i < 6; i++) {
      var z = PAIRS[i][0] * u[0] + PAIRS[i][1] * u[1] + PAIRS[i][2] * u[2];
      out[i] = hw * Math.exp(Math.min(Math.max(z, -50), 50)) - S[5];
    }
    return out;
  }

  function inverse(G, S, th) {
    var um = Math.log((S[6] + S[5]) / (S[4] + S[5]));
    var u = [0, 0, 0], r = torque(G, S, th, innervation(S, u));
    for (var it = 0; it < 60; it++) {
      if (maxabs(r) < 1e-12) return [innervation(S, u), maxabs(u) <= um];
      var jac = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      for (var k = 0; k < 3; k++) {
        var du = u.slice(); du[k] += 1e-7;
        var tk = torque(G, S, th, innervation(S, du));
        for (var q = 0; q < 3; q++) jac[q][k] = (tk[q] - r[q]) / 1e-7;
      }
      if (!(Math.abs(det3(jac)) >= 1e-300)) return [innervation(S, u), false];
      var step = solve3(jac, [-r[0], -r[1], -r[2]]);
      var lam = 1, n0 = maxabs(r), uc = u, rc = r;
      while (true) {
        uc = [u[0] + lam * step[0], u[1] + lam * step[1], u[2] + lam * step[2]];
        rc = torque(G, S, th, innervation(S, uc));
        if ((maxabs(rc) < n0 && maxabs(uc) <= um * 1.5) || lam < 1e-6) break;
        lam *= 0.5;
      }
      if (maxabs(rc) >= n0) return [innervation(S, u), false];
      u = uc; r = rc;
    }
    return [innervation(S, u), false];
  }

  function jacTh(G, S, th, act) {
    var jac = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], h = 1e-7;
    for (var k = 0; k < 3; k++) {
      var tp = th.slice(), tm = th.slice(); tp[k] += h; tm[k] -= h;
      var a = torque(G, S, tp, act), b = torque(G, S, tm, act);
      for (var q = 0; q < 3; q++) jac[q][k] = (a[q] - b[q]) / (2 * h);
    }
    return jac;
  }

  function forward(G, S, act, th0) {
    var th = th0.slice(), tau = torque(G, S, th, act);
    for (var it = 0; it < 50; it++) {
      var jac = jacTh(G, S, th, act);
      if (!(Math.abs(det3(jac)) >= 1e-300)) return [th, false];
      var step = solve3(jac, [-tau[0], -tau[1], -tau[2]]);
      var lam = 1, n0 = norm(tau), cand = th, tc = tau;
      while (true) {
        cand = [th[0] + lam * step[0], th[1] + lam * step[1], th[2] + lam * step[2]];
        tc = torque(G, S, cand, act);
        if (norm(tc) < n0 || lam < 1e-4) break;
        lam *= 0.5;
      }
      th = cand; tau = tc;
      if (lam * norm(step) < 1e-11) return [th, true];
    }
    return [th, false];
  }

  function listingTheta(h, v) {
    var d = [Math.cos(v) * Math.cos(h), Math.sin(v), -Math.cos(v) * Math.sin(h)];
    var axis = [0, -d[2], d[1]], s = norm(axis);
    if (s < 1e-15) return [0, 0, 0];
    var ang = Math.atan2(s, d[0]);
    return [axis[0] / s * ang, axis[1] / s * ang, axis[2] / s * ang];
  }
  function mirror(th) { return [-th[0], -th[1], th[2]]; }

  function worldFick(thw) {
    var rm = rotmat(thw);
    var h = Math.atan2(rm[2][0], rm[0][0]);
    var v = Math.asin(Math.min(Math.max(rm[1][0], -1), 1));
    var ry = [[Math.cos(h), 0, -Math.sin(h)], [0, 1, 0], [Math.sin(h), 0, Math.cos(h)]];
    var rz = [[Math.cos(v), -Math.sin(v), 0], [Math.sin(v), Math.cos(v), 0], [0, 0, 1]];
    var rx = matmul(transpose(matmul(ry, rz)), rm);
    return [h, v, Math.atan2(rx[2][1], rx[1][1])];
  }

  function saturatedActOk(Gn, Sn, hAnat, v) {
    var res = inverse(Gn, Sn, listingTheta(hAnat, v));
    if (res[1]) return [res[0], true];
    var lo = 0, hi = 1;
    var r0 = inverse(Gn, Sn, [0, 0, 0]), act = r0[0];
    if (!r0[1]) return [act, false];
    for (var it = 0; it < 40; it++) {
      var mid = 0.5 * (lo + hi);
      var rm = inverse(Gn, Sn, listingTheta(mid * hAnat, mid * v));
      if (rm[1]) { act = rm[0]; lo = mid; } else { hi = mid; }
    }
    return [act, true];
  }

  function response(G, S, Gn, Sn, right, ch, cv, th0) {
    var hAnat = (right ? -ch : ch) + S[10];
    var sa = saturatedActOk(Gn, Sn, hAnat, cv);
    if (!sa[1]) return [th0, false];
    return forward(G, S, sa[0], th0);
  }

  function aim(G, S, Gn, Sn, right, c, th0) {          // -> [h, v, ok, theta]
    var res = response(G, S, Gn, Sn, right, c[0], c[1], th0);
    var th = res[0], f = worldFick(right ? th : mirror(th));
    return [f[0], f[1], res[1], th];
  }

  function newtonCmd(Gf, Sf, Gfn, Sfn, fixRight, th, tv, cmd) {   // -> [cmd, theta, ok]
    var theta = [0, 0, 0];
    var a = aim(Gf, Sf, Gfn, Sfn, fixRight, cmd, theta);
    if (!a[2]) return [cmd, theta, false];
    var buf = a[3];
    theta = buf.slice();
    var r = [a[0] - th, a[1] - tv];
    for (var it = 0; it < 30; it++) {
      if (maxabs(r) < 1e-10) return [cmd, theta, true];
      var jac = [[0, 0], [0, 0]];
      for (var k = 0; k < 2; k++) {
        var ck = cmd.slice(); ck[k] += 1e-6;
        var ak = aim(Gf, Sf, Gfn, Sfn, fixRight, ck, theta);
        buf = ak[3];
        if (!ak[2]) return [cmd, theta, false];
        jac[0][k] = (ak[0] - th - r[0]) / 1e-6;
        jac[1][k] = (ak[1] - tv - r[1]) / 1e-6;
      }
      var det = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
      if (!(Math.abs(det) >= 1e-300)) return [cmd, theta, false];
      var step = solve2(jac, [-r[0], -r[1]]);
      var lam = 1, accepted = false, rn = r.slice();
      while (lam >= 1e-4) {
        var cand = [cmd[0] + lam * step[0], cmd[1] + lam * step[1]];
        if (maxabs(cand) <= CMD_MAX) {
          var an = aim(Gf, Sf, Gfn, Sfn, fixRight, cand, theta);
          buf = an[3];
          rn = [an[0] - th, an[1] - tv];
          if (an[2] && maxabs(rn) < maxabs(r)) { accepted = true; break; }
        }
        lam *= 0.5;
      }
      if (!accepted) return [cmd, theta, false];
      cmd = [cmd[0] + lam * step[0], cmd[1] + lam * step[1]];
      r = rn;
      theta = buf.slice();
    }
    return [cmd, theta, maxabs(r) < 1e-10];
  }
  function solve2(m, b) {            // 部分主元，与 LAPACK 的 2×2 LU 相同
    if (Math.abs(m[1][0]) > Math.abs(m[0][0])) { m = [m[1], m[0]]; b = [b[1], b[0]]; }
    var f = m[1][0] / m[0][0], a11 = m[1][1] - f * m[0][1], b1 = b[1] - f * b[0];
    var x1 = b1 / a11;
    return [(b[0] - m[0][1] * x1) / m[0][0], x1];
  }

  function start(c0, k) {
    var n1 = START_SCALES.length, n2 = n1 + START_OFFSETS.length, n3 = n2 + 2 * START_COMP_SCALES.length, s;
    if (k < n1) s = [c0[0] * START_SCALES[k], c0[1] * START_SCALES[k]];
    else if (k < n2) s = [c0[0] + START_OFFSETS[k - n1][0], c0[1] + START_OFFSETS[k - n1][1]];
    else if (k < n3) { var j = k - n2; s = c0.slice(); s[j % 2] = c0[j % 2] * START_COMP_SCALES[Math.floor(j / 2)]; }
    else s = START_GRID[k - n3].slice();
    return [Math.min(Math.max(s[0], -CMD_MAX), CMD_MAX), Math.min(Math.max(s[1], -CMD_MAX), CMD_MAX)];
  }

  /* 注视眼 fixRight 注视 (th, tv)（世界坐标 Fick 角，rad）时的偏斜 [H Δ, V Δ, T °] 与结果码（0 成功 / 1 注视眼对不准 / 2 非注视眼失败） */
  function deviationCode(P, fixRight, th, tv) {
    var Gf, Sf, Gfn, Sfn, Go, So, Gon, Son;
    if (fixRight) { Gf = P.GR; Sf = P.SR; Gfn = P.GRn; Sfn = P.SRn; Go = P.GL; So = P.SL; Gon = P.GLn; Son = P.SLn; }
    else { Gf = P.GL; Sf = P.SL; Gfn = P.GLn; Sfn = P.SLn; Go = P.GR; So = P.SR; Gon = P.GRn; Son = P.SRn; }
    var c0 = [fixRight ? th + Sf[10] : th - Sf[10], tv];
    var ok = false, cmd = c0, theta = [0, 0, 0];
    for (var k = 0; k < N_START; k++) {
      var res = newtonCmd(Gf, Sf, Gfn, Sfn, fixRight, th, tv, start(c0, k));
      cmd = res[0]; theta = res[1]; ok = res[2];
      if (ok) break;
    }
    if (!ok) return [[NaN, NaN, NaN], 1];
    var ro = response(Go, So, Gon, Son, !fixRight, cmd[0], cmd[1], mirror(theta));
    if (!ro[1]) return [[NaN, NaN, NaN], 2];
    var thwF = fixRight ? theta : mirror(theta), thwO = fixRight ? mirror(ro[0]) : ro[0];
    var f = worldFick(thwF), o = worldFick(thwO);
    var nasal = fixRight ? 1 : -1;
    var vr = fixRight ? f[1] : o[1], vl = fixRight ? o[1] : f[1];
    return [[100 * Math.tan(nasal * (o[0] - f[0])), 100 * Math.tan(vr - vl), -nasal * (o[2] - f[2]) * DEG], 0];
  }

  function deviations(P, fix, gazesDeg) {      // gazesDeg: [[h, v], ...] 度；返回 [[H, V, T], ...]
    return gazesDeg.map(function (g) { return deviationCode(P, fix === "R", g[0] * RAD, g[1] * RAD)[0]; });
  }

  /* ---------- 手术算子（sim/surgery.py） ---------- */
  function cloneG(G) { return G.map(function (r) { return r.slice(); }); }
  function recess(G, S, i, d) {
    var g = G[i], ins = [g[6], g[7], g[8]], pu = [g[3], g[4], g[5]];
    var ax = cross(ins, pu), an = norm(ax); ax = [ax[0] / an, ax[1] / an, ax[2] / an];
    var phi = d * 1e-3 / S[0], c = Math.cos(phi), s = Math.sin(phi), cr = cross(ax, ins), ad = dot(ax, ins);
    for (var k = 0; k < 3; k++) g[6 + k] = ins[k] * c + cr[k] * s + ax[k] * ad * (1 - c);
  }
  /* plan: [[眼, 肌肉, 术式, 剂量 mm 或 null], ...] -> 术后病人（正常眼不变） */
  function applyPlan(P, plan) {
    var Q = Object.assign({}, P, { GR: cloneG(P.GR), GL: cloneG(P.GL) });
    var seen = {};
    plan.forEach(function (it) {
      var side = it[0], m = it[1], op = it[2], d = it[3], i = MUSCLES.indexOf(m);
      if (seen[side + m]) throw new Error("only one procedure per muscle: " + side + " " + m);
      seen[side + m] = 1;
      var G = side === "R" ? Q.GR : Q.GL, S = side === "R" ? Q.SR : Q.SL;
      if (op === "recess") recess(G, S, i, d);
      else if (op === "resect") G[i][11] -= d * 1e-3;
      else if (op === "remove") G[i][9] *= P.ratio[side][m];
      else throw new Error("unknown procedure: " + op);
    });
    return Q;
  }

  return { MUSCLES: MUSCLES, deviationCode: deviationCode, deviations: deviations, applyPlan: applyPlan,
           listingTheta: listingTheta, worldFick: worldFick, torque: torque, paths: paths };
})();
if (typeof module !== "undefined") module.exports = L1;
