#include "net_eval.h"

#include <iomanip>
#include <ostream>
#include <set>

#include "evaluate.h"
#include "net_task.h"

namespace net_eval {
namespace {

void score_pair(const std::string &pred, const std::string &target, bool *exact, bool *grammar_ok,
                double *precision, double *recall, double *f1) {
  *exact = (pred == target);
  std::vector<net_task::ParsedCommand> parsed;
  *grammar_ok = net_task::parse_commands(pred, &parsed);

  const std::vector<std::string> pred_cmds = net_task::split_commands_loose(pred);
  const std::vector<std::string> tgt_cmds = net_task::split_commands_loose(target);
  const std::set<std::string> ps(pred_cmds.begin(), pred_cmds.end());
  const std::set<std::string> ts(tgt_cmds.begin(), tgt_cmds.end());
  int tp = 0;
  for (const auto &c : ps)
    if (ts.count(c)) ++tp;
  const double p = ps.empty() ? (ts.empty() ? 1.0 : 0.0) : static_cast<double>(tp) / ps.size();
  const double r = ts.empty() ? (ps.empty() ? 1.0 : 0.0) : static_cast<double>(tp) / ts.size();
  const double f = (p + r > 0.0) ? 2.0 * p * r / (p + r) : 0.0;
  *precision = p;
  *recall = r;
  *f1 = f;
}

void add(Counts *c, bool exact, bool grammar_ok, double p, double r, double f1) {
  c->n++;
  c->exact += exact ? 1 : 0;
  c->grammar_valid += grammar_ok ? 1 : 0;
  c->precision_sum += p;
  c->recall_sum += r;
  c->f1_sum += f1;
}

}  // namespace

SplitReport evaluate_generation(Model *model, const std::vector<Sample> &samples,
                                const Vocab &vocab, const std::string &split_name, int max_new,
                                std::ostream *dump_preds) {
  SplitReport rep;
  rep.name = split_name;
  for (const auto &s : samples) {
    const std::string pred = greedy_generate(model, s, vocab, max_new);
    bool exact = false, grammar_ok = false;
    double p = 0.0, r = 0.0, f1 = 0.0;
    score_pair(pred, s.command, &exact, &grammar_ok, &p, &r, &f1);

    const int cmd_count =
        std::max<int>(1, static_cast<int>(net_task::split_commands_loose(s.command).size()));
    add(&rep.overall, exact, grammar_ok, p, r, f1);
    add(&rep.by_category[s.category], exact, grammar_ok, p, r, f1);
    add(&rep.by_cmd_count[cmd_count], exact, grammar_ok, p, r, f1);

    if (dump_preds)
      *dump_preds << split_name << "\t" << s.category << "\t" << cmd_count << "\t" << s.intent
                  << "\t" << s.command << "\t" << pred << "\t" << (exact ? 1 : 0) << "\t"
                  << std::fixed << std::setprecision(4) << f1 << "\t" << (grammar_ok ? 1 : 0)
                  << "\n";
  }
  return rep;
}

namespace {
void print_counts(std::ostream &os, const std::string &label, const Counts &c) {
  if (c.n == 0) return;
  os << label << " n=" << c.n << " exact_match=" << static_cast<double>(c.exact) / c.n
     << " grammar_valid=" << static_cast<double>(c.grammar_valid) / c.n
     << " cmd_precision=" << c.precision_sum / c.n << " cmd_recall=" << c.recall_sum / c.n
     << " cmd_f1=" << c.f1_sum / c.n << "\n";
}
}  // namespace

void print_report(std::ostream &os, const SplitReport &r) {
  print_counts(os, "net_eval[" + r.name + "] overall", r.overall);
  for (const auto &[cat, c] : r.by_category)
    print_counts(os, "net_eval[" + r.name + "] category=" + std::string(1, cat), c);
  for (const auto &[n, c] : r.by_cmd_count)
    print_counts(os, "net_eval[" + r.name + "] cmd_count=" + std::to_string(n), c);
}

}  // namespace net_eval
