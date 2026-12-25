  // Conversion rotates EoRA B into the same basis as its dense projection.
  // Both projections must consume the identical rotated activation.
  void correction(Layer &l, bool output, float *x, float *y) {
    if (!l.corr[output][0])
      return;
    float z[32], v[3072];
    mv(l.corr[output][0], x, z, 32, output ? 3072 : D);
    mv(l.corr[output][1], z, v, output ? D : 3072, 32);
    for (int i = 0; i < (output ? D : 3072); i++)
      y[i] += v[i];
  }
  void prepare(Layer &l, Frame &a, int i, int blocks, bool loop) {
    bool full = i % 6 == 5;
    if (i)
      residual(a, blocks, l.s("attention_input.query"), a.mix[0], full ? 3 : 1);
    else
      copy_n(a.cur, D, a.mix[0]);
    for (int j = 0; j < (full || loop ? 3 : 1); j++) {

      copy_n(a.mix[full ? j : 0], D, a.x[j]);
      if (loop)
        control(l, j, a.messages[j], a.x[j]);
      rms(a.x[j], D, l.norm[j]);
      l.att.apply(a.x[j], a.z[j]);
    }
    mv(l.s("self_attn.sink_proj.weight"), a.x[0], a.sink, 24, D);
  }
  void keys(Layer &l, Frame &a, History &h, int t, bool full) {
    correction(l, false, a.z[0], a.q);
    for (int j = 0; j < 2; j++) {

      float *x = j ? a.v : a.k;
      float dyn[32];
      if (full)
        mv(l.dynamic[j], a.x[j + 1], dyn, 32, D);
      conv(h, t, x, 1024, j ? h[t].vc : h[t].kc, l.conv_w[j],
           full ? dyn : nullptr);
    }
    for (int j = 0; j < 8; j++) {
      clip(a.k + j * 128, 128, 22.627417f);
      rms(a.v + j * 128, 128);
    }
#ifdef GHOST_HTP
    h.cache.write(t, a.k, a.v);
#else
    copy_n(a.k, 1024, h[t].k);
    copy_n(a.v, 1024, h[t].v);
#endif
  }
  void attention(Layer &l, Frame &a, History &h, int t, bool global = false, int first_head = 0, int end_head = 24) {
    auto qs = l.s("self_attn.q_proj.norm.scale"),
         rs = l.s("self_attn.relative_position_bias.norm.scale"),
         rp = l.s("self_attn.relative_position_bias.proj");
    for (int j = first_head; j < end_head; j++) {
      auto q = a.q + 128 * j, r = a.rel + 16 * j;
      clip(q, 128, 22.627417f, qs + j * 128);
      clip(r, 16, 8, rs + j * 16);
#ifdef GHOST_HTP
      h.cache.attend(t, j / 3, q, r, rp, a.sink[j], t == h.sibling);
#else
      const int length = global ? t + 1 : min(t + 1, 1024);
      float score[MAXT + 1];
      int offset = (j / 3) * 128;
      for (int lag = 0; lag < length; lag++) {
        float v = dot(q, h[t - lag].k + offset, 128) / sqrtf(128);
        if (lag < 1024)
          for (int k = 0; k < 16; k++)
            v += r[k] * rp[k * 1024 + lag];
        score[lag] = v;
      }
      score[length] = a.sink[j];
      soft(score, length + 1);
      fill_n(q, 128, 0.f);
      for (int lag = 0; lag < length; lag++)
        for (int k = 0; k < 128; k++)
          q[k] += h[t - lag].v[offset + k] * score[lag];
#endif
    }
    if (end_head - first_head == 24) finish_attention(l, a);
  }
  void finish_attention(Layer &l, Frame &a) {
    for (int j = 0; j < 3072; j++)
      a.q[j] *= sig(a.og[j]);
    l.o.apply(a.q, a.ox);
  }
  void route(Layer &l, Frame &a, int i, int blocks, bool loop) {
    if (i % 6 == 0)
      copy_n(a.cur, D, a.blocks[blocks++]);
    else
      for (int j = 0; j < D; j++)
        a.y[j] += a.cur[j];
    copy_n(a.y, D, a.cur);
    float x[D], p[128];
    int ids[128];
    residual(a, blocks, l.s("mlp_input.query"), x);
    if (loop)
      control(l, 3, a.messages[3], x);
    rms(x, D, l.s("post_attention_layernorm.weight"));
    mv(l.s("mlp.gate.weight"), x, p, 128, D);
    auto bias = f.get("router_bias") + 128 * i;
    for (int j = 0; j < 128; j++) {
      ids[j] = j;
      p[j] = sig(p[j]);
    }
    partial_sort(ids, ids + 8, ids + 128,
                 [&](int a, int b) { return p[a] + bias[a] > p[b] + bias[b]; });
#ifdef GHOST_TRACE
    // Control experiment only. Keep native probabilities and change just
    // the selected set, in the reference's order of accumulation.
    if (fixed_routes) {
      auto forced = fixed_routes + ((&a - frames.get()) * 48 + trace_visit) * 8;
      for (int k = 0; k < 8; k++)
        ids[7 - k] = forced[k];
    }
#endif
    float total = 0;
    for (int k = 0; k < 8; k++)
      total += p[ids[k]];
    for (int k = 0; k < 8; k++) {
      a.ids[k] = ids[7 - k];
      a.scores[k] = p[ids[7 - k]] * 8 / total;
    }
    l.gu.apply(x, a.in);
    if (approximate)
      a.scale[8] = quantize(a.in, a.qin, D);
  }
