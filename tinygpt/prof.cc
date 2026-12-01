#include "prof.h"

#include <cstring>
#include <iomanip>
#include <ostream>
#include <vector>

namespace prof {

Stat g_stat[kCount];

namespace {

struct Info {
  const char *name;
  const char *group;
  const char *phase;
};

// Same order as enum Section.
const Info kInfo[] = {
    {"embedding_fwd", "embedding", "forward"},
    {"layernorm_fwd", "layernorm", "forward"},
    {"linear_fwd_qkv", "linear", "forward"},
    {"attention_fwd", "attention", "forward"},
    {"linear_fwd_out", "linear", "forward"},
    {"residual_add", "elementwise", "forward"},
    {"linear_fwd_ff1", "linear", "forward"},
    {"relu_fwd", "elementwise", "forward"},
    {"linear_fwd_ff2", "linear", "forward"},
    {"linear_fwd_cls", "linear", "forward"},
    {"softmax_ce_fwd", "loss", "forward"},
    {"kv_cache_store", "kv_cache", "forward"},
    {"greedy_pick", "sampling", "forward"},

    {"softmax_ce_bwd", "loss", "backward"},
    {"linear_bwd_cls", "linear", "backward"},
    {"layernorm_bwd", "layernorm", "backward"},
    {"linear_bwd_ff2", "linear", "backward"},
    {"relu_bwd", "elementwise", "backward"},
    {"linear_bwd_ff1", "linear", "backward"},
    {"linear_bwd_out", "linear", "backward"},
    {"attention_bwd", "attention", "backward"},
    {"linear_bwd_qkv", "linear", "backward"},
    {"embedding_bwd", "embedding", "backward"},

    {"make_batch", "batch", "step"},
    {"zero_grad", "optimizer", "step"},
    {"grad_norm_clip", "optimizer", "step"},
    {"sgd_step", "optimizer", "step"},
};
static_assert(sizeof(kInfo) / sizeof(kInfo[0]) == kCount, "kInfo must match enum Section");

struct Total {
  const char *key;
  double sec = 0.0;
  double flops = 0.0;
};

// Adds a section to the total named `key`, keeping first-seen order.
void accumulate(std::vector<Total> *totals, const char *key, const Stat &st) {
  for (Total &t : *totals)
    if (std::strcmp(t.key, key) == 0) {
      t.sec += st.sec;
      t.flops += st.flops;
      return;
    }
  totals->push_back({key, st.sec, st.flops});
}

void print_rate(std::ostream &os, double flops, double sec) {
  if (flops > 0.0 && sec > 0.0) os << " gflops=" << flops / sec * 1e-9;
}

}  // namespace

void reset() {
  for (Stat &s : g_stat) s = Stat();
}

void report(std::ostream &os, const char *tag, double total_sec) {
  const auto flags = os.flags();
  const auto prec = os.precision();
  os << std::fixed;

  std::vector<Total> groups, phases;
  double measured = 0.0;
  for (int i = 0; i < kCount; ++i) {
    const Stat &st = g_stat[i];
    if (st.calls == 0) continue;
    measured += st.sec;
    accumulate(&groups, kInfo[i].group, st);
    accumulate(&phases, kInfo[i].phase, st);
    os << "profile[" << tag << "] section=" << kInfo[i].name << " group=" << kInfo[i].group
       << " phase=" << kInfo[i].phase << " calls=" << st.calls << std::setprecision(3)
       << " time_ms=" << st.sec * 1e3 << std::setprecision(4)
       << " share=" << st.sec / total_sec;
    print_rate(os, st.flops, st.sec);
    os << "\n";
  }
  for (const Total &t : groups) {
    os << "profile[" << tag << "] group=" << t.key << std::setprecision(3)
       << " time_ms=" << t.sec * 1e3 << std::setprecision(4) << " share=" << t.sec / total_sec;
    print_rate(os, t.flops, t.sec);
    os << "\n";
  }
  for (const Total &t : phases)
    os << "profile[" << tag << "] phase=" << t.key << std::setprecision(3)
       << " time_ms=" << t.sec * 1e3 << std::setprecision(4) << " share=" << t.sec / total_sec
       << "\n";
  // Whatever the scopes do not cover: logging, loop control, loss bookkeeping.
  os << "profile[" << tag << "] unaccounted" << std::setprecision(3)
     << " time_ms=" << (total_sec - measured) * 1e3 << std::setprecision(4)
     << " share=" << (total_sec - measured) / total_sec << "\n";

  os.flags(flags);
  os.precision(prec);
}

}  // namespace prof
