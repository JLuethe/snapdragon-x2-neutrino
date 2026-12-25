#pragma once
// Reuse each activation load for adjacent expert rows. Both accumulators
// stay in vector registers until the final horizontal sums.
static inline void dot_pair(const int8_t *w, const int8_t *x, int n, int *v) {
  HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
  for (int i = 0; i < n; i += 128) {
    auto z = *(const HVX_Vector *)(x + i);
    a = Q6_Vw_vadd_VwVw(a, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(w + i), z));
    b = Q6_Vw_vadd_VwVw(b, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(w + i + n), z));
  }
  for (int i = 64; i >= 4; i /= 2) {
    a = Q6_Vw_vadd_VwVw(a, Q6_V_vror_VR(a, i));
    b = Q6_Vw_vadd_VwVw(b, Q6_V_vror_VR(b, i));
  }
  v[0] = Q6_R_vextract_VR(a, 0);
  v[1] = Q6_R_vextract_VR(b, 0);
}

// The expert widths are multiples of a 128-byte HVX vector. Rows share
// each activation load. Keep one signed 32-bit vector accumulator per row.
template <int Rows>
static inline void dot_rows(const int8_t *w, const int8_t *x, int n, int *v) {
  static_assert(Rows == 4 || Rows == 8);
  HVX_Vector acc[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r)
    acc[r] = Q6_V_vzero();
  for (int i = 0; i < n; i += 128) {
    auto z = *(const HVX_Vector *)(x + i);
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      auto row = *(const HVX_Vector *)(w + r * n + i);
      acc[r] = Q6_Vw_vadd_VwVw(acc[r], Q6_Vw_vrmpy_VbVb(row, z));
    }
  }
  for (int shift = 64; shift >= 4; shift /= 2) {
#pragma unroll
    for (int r = 0; r < Rows; ++r)
      acc[r] = Q6_Vw_vadd_VwVw(acc[r], Q6_V_vror_VR(acc[r], shift));
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r)
    v[r] = Q6_R_vextract_VR(acc[r], 0);
}
