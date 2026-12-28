// Extended evaluation for --task net: exact match, order-insensitive
// command-set precision/recall/F1, grammar validity, broken down by input
// category (T/P/C/N/M) and by target command count (1/2/3).
#pragma once

#include <iosfwd>
#include <map>
#include <string>
#include <vector>

#include "data.h"
#include "model.h"

namespace net_eval {

struct Counts {
  int n = 0;
  int exact = 0;
  int grammar_valid = 0;
  double precision_sum = 0.0, recall_sum = 0.0, f1_sum = 0.0;
};

struct SplitReport {
  std::string name;
  Counts overall;
  std::map<char, Counts> by_category;  // 'T','P','C','N','M'
  std::map<int, Counts> by_cmd_count;  // number of target commands: 1, 2, 3
};

// Greedy-generates every sample in `samples` and scores it against its
// target. If `dump_preds` is non-null, appends one TSV line per sample
// ("split\tcategory\tcmd_count\tintent\ttarget\tprediction\texact\tf1\tgrammar_ok").
SplitReport evaluate_generation(Model *model, const std::vector<Sample> &samples,
                                const Vocab &vocab, const std::string &split_name, int max_new,
                                std::ostream *dump_preds);

void print_report(std::ostream &os, const SplitReport &r);

}  // namespace net_eval
