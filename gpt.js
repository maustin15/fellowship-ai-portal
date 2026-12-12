(function (root) {
  function erf(x) {
    const s = x < 0 ? -1 : 1; x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  }

  function createModel(cfg, data) {
    const C = cfg.n_embd, H = cfg.n_head, hs = C / H, L = cfg.n_layer, V = cfg.vocab_size, B = cfg.block_size;
    let off = 0;
    const take = (n) => { const a = data.subarray(off, off + n); off += n; return a; };
    const wte = take(V * C), wpe = take(B * C), layers = [];
    for (let i = 0; i < L; i++) layers.push({
      ln1: take(C), attn: take(3 * C * C), proj: take(C * C), ln2: take(C), fc: take(4 * C * C), mlp: take(4 * C * C)
    });
    const lnf = take(C), head = cfg.tied ? wte : take(V * C);

    const x = new Float32Array(B * C), h = new Float32Array(B * C), qkv = new Float32Array(B * 3 * C),
      y = new Float32Array(B * C), f = new Float32Array(B * 4 * C), att = new Float32Array(B), logits = new Float32Array(V);

    function layerNorm(src, dst, w, T) {
      for (let t = 0; t < T; t++) {
        const o = t * C; let m = 0, v = 0;
        for (let i = 0; i < C; i++) m += src[o + i];
        m /= C;
        for (let i = 0; i < C; i++) { const d = src[o + i] - m; v += d * d; }
        const r = 1 / Math.sqrt(v / C + 1e-5);
        for (let i = 0; i < C; i++) dst[o + i] = (src[o + i] - m) * r * w[i];
      }
    }
    function matmul(src, inDim, W, outDim, dst, T, add) {
      for (let t = 0; t < T; t++) {
        const so = t * inDim, dO = t * outDim;
        for (let j = 0; j < outDim; j += 4) {
          const w0 = j * inDim, w1 = w0 + inDim, w2 = w1 + inDim, w3 = w2 + inDim;
          let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
          for (let i = 0; i < inDim; i++) {
            const v = src[so + i];
            s0 += W[w0 + i] * v; s1 += W[w1 + i] * v; s2 += W[w2 + i] * v; s3 += W[w3 + i] * v;
          }
          if (add) { dst[dO + j] += s0; dst[dO + j + 1] += s1; dst[dO + j + 2] += s2; dst[dO + j + 3] += s3; }
          else { dst[dO + j] = s0; dst[dO + j + 1] = s1; dst[dO + j + 2] = s2; dst[dO + j + 3] = s3; }
        }
      }
    }

    function forward(tokens) {
      const T = tokens.length;
      for (let t = 0; t < T; t++) {
        const e = tokens[t] * C, p = t * C, o = t * C;
        for (let i = 0; i < C; i++) x[o + i] = wte[e + i] + wpe[p + i];
      }
      const scale = 1 / Math.sqrt(hs);
      for (const ly of layers) {
        layerNorm(x, h, ly.ln1, T);
        matmul(h, C, ly.attn, 3 * C, qkv, T, false);
        for (let hd = 0; hd < H; hd++) {
          for (let t = 0; t < T; t++) {
            const qo = t * 3 * C + hd * hs; let mx = -Infinity;
            for (let s = 0; s <= t; s++) {
              const ko = s * 3 * C + C + hd * hs; let d = 0;
              for (let i = 0; i < hs; i++) d += qkv[qo + i] * qkv[ko + i];
              d *= scale; att[s] = d; if (d > mx) mx = d;
            }
            let sum = 0;
            for (let s = 0; s <= t; s++) { att[s] = Math.exp(att[s] - mx); sum += att[s]; }
            const yo = t * C + hd * hs;
            for (let i = 0; i < hs; i++) y[yo + i] = 0;
            for (let s = 0; s <= t; s++) {
              const a = att[s] / sum, vo = s * 3 * C + 2 * C + hd * hs;
              for (let i = 0; i < hs; i++) y[yo + i] += a * qkv[vo + i];
            }
          }
        }
        matmul(y, C, ly.proj, C, x, T, true);
        layerNorm(x, h, ly.ln2, T);
        matmul(h, C, ly.fc, 4 * C, f, T, false);
        for (let i = 0; i < T * 4 * C; i++) { const v = f[i]; f[i] = 0.5 * v * (1 + erf(v * Math.SQRT1_2)); }
        matmul(f, 4 * C, ly.mlp, C, x, T, true);
      }
      const last = new Float32Array(C);
      layerNorm(x.subarray((T - 1) * C, T * C), last, lnf, 1);
      matmul(last, C, head, V, logits, 1, false);
      return logits;
    }

    function sample(logits, temperature, rand) {
      let mx = -Infinity;
      for (let i = 0; i < V; i++) if (logits[i] > mx) mx = logits[i];
      const p = new Float64Array(V); let sum = 0;
      for (let i = 0; i < V; i++) { p[i] = Math.exp((logits[i] - mx) / temperature); sum += p[i]; }
      let r = rand() * sum;
      for (let i = 0; i < V; i++) { r -= p[i]; if (r <= 0) return i; }
      return V - 1;
    }

    return { forward, sample, blockSize: B };
  }

  root.createModel = createModel;
  if (typeof module !== "undefined") module.exports = { createModel };
})(typeof self !== "undefined" ? self : globalThis);
