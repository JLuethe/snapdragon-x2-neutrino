// Use the same lookup table, signed activations, and per-row scales as HVX.
void signed_experts() {
  int c = projection, n = c ? 1152 : D;
  auto weight = vt + 1152 * 1024;
  auto decoded = (int8_t *)(vt + 262144);
  alignas(128) int offsets[32];
  for (int i = 0; i < 32; i++)
    offsets[i] = i * 128;
  for (int e = 0; e < task_count; e++) {
    auto &t = tasks[e];
    for (int b = 0; b < t.count; b++) {
      auto &a = frames[t.tok[b]];
      matrix8::activate(vt, c ? a.qh[t.slot[b]] : a.qin, b, n);
    }
    for (int row = 0; row < D; row += 32) {
      auto src = stage_rows(vt, t.p + row * t.stride, t.stride);
      int sums[9][32] = {}, out[B][32] = {};
      for (int lane = 0; lane < 32; lane++) {
        unpack(src + lane * t.stride, t.r, n, vt, decoded);
        auto off =
            Q6_Vw_vadd_VwVw(*(HVX_Vector *)offsets, Q6_V_vsplat_R(lane * 4));
        for (int k = 0; k < n; k += 128) {
          auto v = *(HVX_Vector *)(decoded + k);
          Q6_vscatter_RMVwV((uintptr_t)(weight + k * 32), 4095, off, v);
          auto sum = Q6_Vw_vrmpy_VbVb(v, Q6_V_vsplat_R(0x01010101));
          for (int s = 64; s >= 4; s /= 2)
            sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, s));
          sums[k / 256][lane] += int(Q6_R_vextract_VR(sum, 0));
        }
      }
      asm volatile(
          "vmem(%0+#0):scatter_release\n v0 = vmem(%0+#0)" ::"r"(weight)
          : "v0", "memory");
      for (int k = 0; k < n; k += 256)
        matrix8::product(vt, weight + k * 32, sums[k / 256], k, min(256, n - k),
                         t.count, out);
      for (int b = 0; b < t.count; b++) {
        auto &a = frames[t.tok[b]];
        int slot = t.slot[b];
        for (int lane = 0; lane < 32; lane++) {
          int j = c ? row + lane : (row + lane) / 2 + 1152 * (lane % 2);
          (c ? a.down[slot] : a.gate[slot])[j] =
              out[b][lane] * a.scale[c ? slot : 8] * (t.alpha[j] / 32);
        }
      }
    }
  }
}
