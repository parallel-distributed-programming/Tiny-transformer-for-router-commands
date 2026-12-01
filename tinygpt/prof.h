// Wall-clock profile of the training step, the teacher-forced evaluation and
// the generation, broken down by operation.
//
//   { PROF_SCOPE(prof::kLinearFwdQkv, flops); linear_forward(...); }
//
// adds the elapsed time of the block (and its FLOP count, when given) to that
// section. prof::reset() clears every section; prof::report() prints them.
//
// The scopes sit at the call sites in model.cc / main.cc, not inside ops.cc,
// so the kernels can be rewritten (OpenMP, SIMD, ...) and still be measured
// the same way. For asynchronous GPU kernels, synchronize before a scope ends.
//
// Overhead: two clock reads per scope, about 60 scopes per weight update,
// i.e. microseconds against ~170 ms per update. Generation has ~25 scopes per
// character (one row each), so there the overhead is a few percent; see README.
//
// Not thread-safe: g_stat is shared. Keep scopes outside parallel regions (as
// now: they wrap whole kernel calls), or give each thread its own counters.
#pragma once

#include <chrono>
#include <iosfwd>

namespace prof {

enum Section {
  // forward
  kEmbedFwd, kLayerNormFwd, kLinearFwdQkv, kAttentionFwd, kLinearFwdOut, kResidualAdd,
  kLinearFwdFf1, kReluFwd, kLinearFwdFf2, kLinearFwdCls, kSoftmaxCeFwd,
  // generation only (decode_step / greedy_generate)
  kKvCacheStore, kGreedyPick,
  // backward
  kSoftmaxCeBwd, kLinearBwdCls, kLayerNormBwd, kLinearBwdFf2, kReluBwd, kLinearBwdFf1,
  kLinearBwdOut, kAttentionBwd, kLinearBwdQkv, kEmbedBwd,
  // rest of a training step
  kMakeBatch, kZeroGrad, kGradNormClip, kSgdStep,
  kCount
};

struct Stat {
  double sec = 0.0;
  long calls = 0;
  double flops = 0.0;
};
extern Stat g_stat[kCount];

class Scope {
 public:
  explicit Scope(Section s, double flops = 0.0) : s_(s), flops_(flops), t0_(Clock::now()) {}
  ~Scope() {
    Stat &st = g_stat[s_];
    st.sec += std::chrono::duration<double>(Clock::now() - t0_).count();
    st.calls += 1;
    st.flops += flops_;
  }
  Scope(const Scope &) = delete;
  Scope &operator=(const Scope &) = delete;

 private:
  using Clock = std::chrono::steady_clock;
  Section s_;
  double flops_;
  Clock::time_point t0_;
};

void reset();
// One line per section, per group (linear, attention, ...) and per phase
// (forward, backward, step), with shares of total_sec. Lines start with
// "profile[<tag>]" so that tools/summarize_runs.py can collect them.
void report(std::ostream &os, const char *tag, double total_sec);

}  // namespace prof

#define PROF_CAT2(a, b) a##b
#define PROF_CAT(a, b) PROF_CAT2(a, b)
#define PROF_SCOPE(...) ::prof::Scope PROF_CAT(prof_scope_, __LINE__)(__VA_ARGS__)
