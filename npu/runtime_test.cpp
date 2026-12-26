// Host state-machine test. The synthetic RPC predicts successor token IDs.
// No firmware, device or model is needed.
#include <cassert>
#include "runtime.cpp"
static uint8_t arena[2 * M];
static int *control = (int *)arena;
static std::vector<int> output;
static int restores, rejections, promotions, fusions;
static bool reject, abort_run;
static int stream(int value) {
  if (value >= 0)
    output.push_back(value);
  return abort_run;
}
extern "C" int run_htp(uint32_t op, uint32_t, uint32_t *us) {
  *us = 1;
  switch (op) {
  case 35:
    rejections++;
    fusions++;
    break;
  case 9:
    fusions++;
    break;
  case 7:
    control[3] = control[1] + 1;
    break;
  case 10:
    control[53] = control[1] + 1;
    control[3] = control[1] + (reject ? 2 : 1);
    break;
  case 23:
    promotions++;
    break;
  case 13:
    rejections++;
    break;
  case 21:
    control[52] = 32;
    memset(arena + M, 123, 32);
    break;
  case 22:
    assert(arena[M] == 123);
    restores++;
    break;
  }
  return 0;
}
int main() {
  static Slice table[24 * 257 + 4]{};
  static uint8_t tier[V]{}, row[4608]{};
  static uint32_t rows[V]{};
  table[24 * 257] = {row, sizeof(row)};
  double stats[10];
  int prompt[] = {7, 8, 9, 10, 11};
  auto native = make_runtime(arena, table, tier, rows, stream, 256, true);
  auto generate = [&](int depth, int length, bool adaptive = false) {
    output.clear();
    assert(!generate_runtime(native, prompt, 5, length, depth, 17, adaptive,
                             stats));
    assert(output.size() == unsigned(length));
    for (int j = 0; j < length; j++)
      assert(output[j] == 5 + j);
  };
  control[51] = 3;
  generate(16, 18);
  assert(stats[4] == 16 && stats[0] == 0);
  prompt[3] = 44;
  reject = true;
  generate(2, 6);
  assert(stats[0] == 3 && restores == 1 && rejections > 0);
  prompt[1] = 9;
  fusions = 0;
  generate(0, 1);
  assert(stats[0] == 0);
  generate(0, 1);
  assert(stats[0] == 5 && stats[6] == 0);
  assert(fusions == 0);
  generate(2, 4);
  assert(stats[0] == 0 && fusions > 0);
  abort_run = true;
  assert(generate_runtime(native, prompt, 5, 2, 1, 17, 0, stats) == -1);
  abort_run = false;
  generate(3, 9, true);
  assert(stats[0] == 0);
  assert(generate_runtime(native, prompt, 5, 1, 17, 17, 0, stats) == -9);
  control[55] = 1;
  generate(1, 8);
  assert(promotions == 3);
  reject = false;
  generate(1, 8);
  assert(promotions == 3);
  free_runtime(native);
}
