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
