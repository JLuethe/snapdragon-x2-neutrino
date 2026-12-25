// Isolated ARM kernels on seeded synthetic gate-sized matrices. Timings include
// expansion on packed paths, exclude one-time conversion and activation
// quantization.
#include "kernel.hpp"
#include "packed.cpp"
#include <arm_sve.h>
#include <chrono>
#include <iostream>
#include <random>
#include <string>
#include <vector>
using namespace std;
constexpr int N = 2304, M = 2304;
alignas(128) int8_t weights[M * N], q[N], table[65536 * 4];
alignas(128) uint8_t bits[M * N / 4];
alignas(128) uint16_t ix[M * N / 4];
alignas(128) half tab16[65536 * 4], dense16[M * N], hx[N];
alignas(128) float tab32[65536 * 4], x[N], out[M], gold[M], dense32[M * N];
alignas(128) bfloat16_t bf[M * N], bx[N];
alignas(128) int8_t inter[M * N], qx[2 * N];
float scale;
int rate;
template <int mode> __attribute__((noinline)) void bench() {
#pragma omp parallel for schedule(static)
  for (int i = 0; i < M; i += 4) {
    if constexpr (mode == 5) {
      dot8<4>(weights + i * N, q, N, out + i);
      for (int j = 0; j < 4; j++)
        out[i + j] *= scale;
    } else if constexpr (mode == 6) {
      for (int row = 0; row < 4; row++) {
        auto s = svdup_s32(0);
        for (int j = 0; j < N; j += svcntb()) {
          auto pg = svwhilelt_b8(j, N);
          s = svdot_s32(s, svld1_s8(pg, weights + (i + row) * N + j),
                        svld1_s8(pg, q + j));
        }
        out[i + row] = svaddv_s32(svptrue_b32(), s) * scale;
      }
    } else if constexpr (mode == 7) {
      for (int row = 0; row < 4; row += 2) {
        int32x4_t s = {};
        for (int j = 0; j < N; j += 8)
          s = vmmlaq_s32(s, vld1q_s8(inter + (i + row) * N + 2 * j),
                         vld1q_s8(qx + 2 * j));
        out[i + row] = s[0] * scale;
        out[i + row + 1] = s[2] * scale;
      }
    } else
      for (int j = i; j < i + 4; j++) {
        const float *input = x;
        if constexpr (mode == 0) {
#define TEST(r)                                                                \
  case r:                                                                      \
    out[j] = project<r>(bits + j * (N * r / 32), x, tab32, N);                 \
    break
          switch (rate) {
            TEST(4);
            TEST(5);
            TEST(6);
            TEST(7);
            TEST(8);
          }
#undef TEST
        } else if constexpr (mode == 1) {
          uint16_t idx[N / 4];
          indices(bits + j * (N * rate / 32), 4, idx, rate);
          float32x4_t s[4] = {};
          for (int k = 0; k < N / 4; k++)
            s[k % 4] =
                vfmaq_f32(s[k % 4], vcvt_f32_f16(vld1_f16(tab16 + 4 * idx[k])),
                          vld1q_f32(x + 4 * k));
          out[j] = sum4(s);
        } else if constexpr (mode == 2 || mode == 3) {
          alignas(128) int8_t temp[N];
          if constexpr (mode == 2)
            unpackrow(bits + j * (N * rate / 32), N * rate / 32, rate, N,
                      (const int32_t *)table, temp);
          else
            lookup(ix + j * N / 4, N / 4, (const int32_t *)table,
                   (int32_t *)temp);
          products<int8_t, 1>(temp, &input, N, out + j);
          out[j] /= 32;
        } else if constexpr (mode == 4) {
          products<int8_t, 1>(weights + j * N, &input, N, out + j);
          out[j] /= 32;
        } else if constexpr (mode == 8)
          out[j] = dot(dense32 + j * N, x, N);
        else if constexpr (mode == 9)
          products<half, 1>(dense16 + j * N, &input, N, out + j);
        else if constexpr (mode == 11) {
          float32x4_t s[4] = {};
          for (int k = 0; k < N; k += 16) {
            for (int a = 0; a < 2; a++) {
              auto u = vld1q_f16(dense16 + j * N + k + 8 * a),
                   v = vld1q_f16(hx + k + 8 * a);
              s[2 * a] = vfmlalq_low_f16(s[2 * a], u, v);
              s[2 * a + 1] = vfmlalq_high_f16(s[2 * a + 1], u, v);
            }
          }
          out[j] = sum4(s);
        } else if constexpr (mode == 10) {
          float32x4_t s = {};
          for (int k = 0; k < N; k += 8)
            s = vbfdotq_f32(s, vld1q_bf16(bf + j * N + k), vld1q_bf16(bx + k));
          out[j] = vaddvq_f32(s);
        }
      }
  }
}
template <int mode> void run(const char *name) {
  bench<mode>();
  if constexpr (mode == 0)
    copy_n(out, M, gold);
  double err = 0, power = 0;
  for (int j = 0; j < M; j++) {
    err += pow(gold[j] - out[j], 2);
    power += pow(gold[j], 2);
  }
  double t[7];
  for (auto &v : t) {
    auto start = chrono::steady_clock::now();
    for (int k = 0; k < 10; k++)
      bench<mode>();
    v = chrono::duration<double, micro>(chrono::steady_clock::now() - start)
            .count() /
        10;
  }
  sort(t, t + 7);
  cout << rate << "," << name << "," << t[3] << "," << sqrt(err / power)
       << endl;
}
int main() {
  mt19937 rng(51);
  for (auto &v : table)
    v = int(rng() % 255) - 127;
  for (int i = 0; i < 65536 * 4; i++)
    tab32[i] = tab16[i] = table[i] / 32.f;
  for (auto &v : x)
    v = float(int(rng() % 1024) - 512) / 512;
  scale = quantize(x, q, N) / 32;
  for (int j = 0; j < N; j += 8) {
    memcpy(qx + 2 * j, q + j, 8);
    memcpy(qx + 2 * j + 8, q + j, 8);
    vst1q_bf16(bx + j, vcombine_bf16(vcvt_bf16_f32(vld1q_f32(x + j)),
                                     vcvt_bf16_f32(vld1q_f32(x + j + 4))));
  }
  cout << "rate,kernel,median_us,relative_l2" << endl;
  for (rate = 4; rate <= 8; rate++) {
    for (auto &v : bits)
      v = rng();
    indices(bits, M * N / 576, ix, rate);
    lookup(ix, M * N / 4, (const int32_t *)table, (int32_t *)weights);
    for (int i = 0; i < M; i += 2)
      for (int k = 0; k < N; k += 8)
        for (int a = 0; a < 2; a++)
          memcpy(inter + i * N + 2 * k + a * 8, weights + (i + a) * N + k, 8);
    run<0>("fp32_table");
    run<1>("fp16_table");
    run<2>("int8_table");
    run<3>("index16");
    run<4>("int8_expanded");
    run<5>("sdot");
    run<6>("sve2");
    run<7>("i8mm");
    if (rate == 4) {
      for (int i = 0; i < M * N; i++)
        dense32[i] = dense16[i] = weights[i] / 32.f;
      for (int i = 0; i < M * N; i += 4)
        vst1_bf16(bf + i, vcvt_bf16_f32(vld1q_f32(dense32 + i)));
      run<8>("dense_fp32");
      run<9>("dense_fp16");
      run<10>("dense_bf16");
      for (int i = 0; i < N; i++)
        hx[i] = x[i];
      run<11>("dense_fp16_fmlal");
    }
  }
}
