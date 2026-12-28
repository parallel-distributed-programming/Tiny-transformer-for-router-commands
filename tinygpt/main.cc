// TinyGPT: serial baseline. Train a small causal transformer to turn a router
// "intent" sentence into a command line, then evaluate on unseen settings.
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <fstream>

#include "config.h"
#include "data.h"
#include "evaluate.h"
#include "model.h"
#include "net_eval.h"
#include "net_task.h"
#include "optimizer.h"
#include "prof.h"

#ifndef BUILD_VARIANT
#define BUILD_VARIANT "unknown"  // set by the Makefile (-DBUILD_VARIANT="...")
#endif

namespace {

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

// Losses fall to 1e-4 and below, where the fixed 4 decimals used for the
// other values would round them away; print 5 significant digits instead.
std::string sci(double x) {
  std::ostringstream ss;
  ss << std::scientific << std::setprecision(4) << x;
  return ss.str();
}

void train(const Config &cfg, Model *model, const std::vector<Example> &train_set) {
  const int n_updates = (cfg.steps + cfg.batch - 1) / cfg.batch;
  MomentumSGD opt(model->params.size(), cfg.momentum);
  std::mt19937 rng(cfg.seed + 123);
  std::uniform_int_distribution<int> pick(0, static_cast<int>(train_set.size()) - 1);

  double run_loss = 0.0;
  long run_targets = 0, total_targets = 0;
  int clipped = 0, done = 0;
  prof::reset();
  const auto t0 = Clock::now();
  for (int u = 0; u < n_updates; ++u) {
    // 1. draw a mini-batch of lines
    const int B = std::min(cfg.batch, cfg.steps - done);
    Batch batch;
    {
      PROF_SCOPE(prof::kMakeBatch);
      std::vector<const Example *> group;
      for (int b = 0; b < B; ++b) group.push_back(&train_set[pick(rng)]);
      batch = make_batch(group);
    }

    // 2. forward + backward (gradient of the mean loss over the batch)
    { PROF_SCOPE(prof::kZeroGrad);
      std::fill(model->grads.data.begin(), model->grads.data.end(), 0.0f); }
    const LossStats st = model->forward(batch);
    model->backward(batch);

    // 3. clip and update
    float *g = model->grads.data.data();
    const size_t n = model->grads.size();
    {
      PROF_SCOPE(prof::kGradNormClip);
      const double norm = grad_norm(g, n);
      if (!std::isfinite(norm)) throw std::runtime_error("non-finite gradient");
      if (norm > cfg.clip_norm) {
        scale_grad(g, n, static_cast<float>(cfg.clip_norm / norm));
        ++clipped;
      }
    }
    { PROF_SCOPE(prof::kSgdStep);
      opt.step(model->params.data.data(), g, learning_rate(cfg, u, n_updates)); }

    // 4. report
    run_loss += st.loss_sum;
    run_targets += st.n_targets;
    total_targets += st.n_targets;
    const int prev = done;
    done += B;
    if (done / cfg.print_every != prev / cfg.print_every || done == cfg.steps) {
      std::cout << "step " << done << " avg_train_loss=" << sci(run_loss / run_targets)
                << " lr=" << learning_rate(cfg, u, n_updates)
                << " time_s=" << seconds_since(t0) << std::endl;
      run_loss = 0.0;
      run_targets = 0;
    }
  }
  const double sec = seconds_since(t0);
  std::cout << "training_time_ms=" << sec * 1000.0 << "\n"
            << "weight_updates=" << n_updates << " clipped_updates=" << clipped << "\n"
            << "training_characters_per_second=" << total_targets / sec << "\n"
            << "training_ms_per_update=" << sec * 1000.0 / n_updates << "\n";
  prof::report(std::cout, "train", sec);
}

// --task wifi: unchanged from the original app.cc/tinygpt behavior.
int run_wifi(const Config &cfg) {
  const auto t_all = Clock::now();

  const std::vector<Sample> train_samples = make_dataset(cfg.train_samples, cfg.seed, false);
  const std::vector<Sample> test_samples = make_dataset(cfg.test_samples, cfg.seed, true);
  const Vocab vocab = build_vocab(train_samples);
  const std::vector<Example> train_set = encode_dataset(train_samples, vocab);
  const std::vector<Example> test_set = encode_dataset(test_samples, vocab);

  const ModelDims dims{vocab.size(), cfg.d_model, cfg.n_head, cfg.d_ff, cfg.n_layer, cfg.batch};
  Model model(dims, cfg.seed + 7);
  std::cout << "vocab_size=" << vocab.size() << " parameters=" << model.params.size() << "\n";

  try {
    if (cfg.load_weights.empty()) {
      train(cfg, &model, train_set);
      if (!cfg.save_weights.empty()) {
        model.save(cfg.save_weights, vocab);
        std::cout << "saved weights to " << cfg.save_weights << "\n";
      }
    } else {
      model.load(cfg.load_weights, vocab);  // inference only: no training
      std::cout << "loaded weights from " << cfg.load_weights << " (training skipped)\n";
    }
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }

  // ---- inference: teacher-forced evaluation + greedy generation ----
  const auto t_inf = Clock::now();
  prof::reset();
  auto t0 = Clock::now();
  const LossStats st = teacher_forced_eval(&model, test_set, cfg.batch);
  const double eval_sec = seconds_since(t0);
  std::cout << "test_command_teacher_forced_loss=" << sci(st.loss_sum / st.n_targets) << "\n"
            << "test_command_next_char_accuracy="
            << static_cast<double>(st.n_correct) / st.n_targets << "\n"
            << "teacher_forced_eval_time_ms=" << eval_sec * 1000.0 << "\n";
  prof::report(std::cout, "eval", eval_sec);

  prof::reset();
  t0 = Clock::now();
  const int n_eval = std::min(cfg.eval_exact_n, static_cast<int>(test_samples.size()));
  int exact = 0;
  for (int i = 0; i < n_eval; ++i) {
    const std::string pred = greedy_generate(&model, test_samples[i], vocab, 220);
    if (pred == test_samples[i].command) ++exact;
    if (i < 3)
      std::cout << "example_intent=" << test_samples[i].intent
                << "\nexample_expected=" << test_samples[i].command
                << "\nexample_generated=" << pred << "\n";
  }
  const double gen_sec = seconds_since(t0);
  std::cout << "exact_command_match_rate=" << static_cast<double>(exact) / n_eval << " ("
            << exact << "/" << n_eval << ")\n"
            << "generation_time_ms=" << gen_sec * 1000.0 << "\n";
  prof::report(std::cout, "gen", gen_sec);
  std::cout << "inference_time_ms=" << seconds_since(t_inf) * 1000.0 << "\n"
            << "total_time_ms=" << seconds_since(t_all) * 1000.0 << "\n";
  return 0;
}

// --task net: Option 2 (connectivity / routing / ACL). See
// docs/option2-net-task.md for the dataset, split and metric design.
int run_net(const Config &cfg) {
  net_task::NetDataset ds = net_task::make_net_dataset(
      cfg.seed, cfg.train_samples, cfg.net_val_samples, cfg.test_samples,
      cfg.net_unseen_test_i_samples, cfg.net_unseen_test_ii_samples);
  std::cout << "net_split_sizes: train=" << ds.train.size() << " val=" << ds.val.size()
            << " seen_test=" << ds.seen_test.size() << " unseen_test_i=" << ds.unseen_test_i.size()
            << " unseen_test_ii=" << ds.unseen_test_ii.size() << "\n";

  if (cfg.check_data) {
    const net_task::CheckReport report = net_task::check_dataset(ds);
    net_task::print_report(std::cout, report);
    return report.ok ? 0 : 1;
  }
  if (!cfg.dump_data.empty()) {
    net_task::dump_dataset(ds, cfg.dump_data);
    std::cout << "wrote " << cfg.dump_data << "\n";
    return 0;
  }

  const auto t_all = Clock::now();
  const Vocab vocab = build_fixed_vocab();
  const std::vector<Example> train_set = encode_dataset(ds.train, vocab);

  const ModelDims dims{vocab.size(), cfg.d_model, cfg.n_head, cfg.d_ff, cfg.n_layer, cfg.batch};
  Model model(dims, cfg.seed + 7);
  std::cout << "vocab_size=" << vocab.size() << " parameters=" << model.params.size() << "\n";

  try {
    if (cfg.load_weights.empty()) {
      train(cfg, &model, train_set);
      if (!cfg.save_weights.empty()) {
        model.save(cfg.save_weights, vocab);
        std::cout << "saved weights to " << cfg.save_weights << "\n";
      }
    } else {
      model.load(cfg.load_weights, vocab);  // inference only: no training
      std::cout << "loaded weights from " << cfg.load_weights << " (training skipped)\n";
    }
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }

  // ---- inference: teacher-forced evaluation (on Seen-Test) ----
  const auto t_inf = Clock::now();
  const std::vector<Example> seen_test_set = encode_dataset(ds.seen_test, vocab);
  auto t0 = Clock::now();
  const LossStats st = teacher_forced_eval(&model, seen_test_set, cfg.batch);
  const double eval_sec = seconds_since(t0);
  std::cout << "test_command_teacher_forced_loss=" << sci(st.loss_sum / st.n_targets) << "\n"
            << "test_command_next_char_accuracy="
            << static_cast<double>(st.n_correct) / st.n_targets << "\n"
            << "teacher_forced_eval_time_ms=" << eval_sec * 1000.0 << "\n";

  // ---- extended evaluation: exact match, command-set F1, grammar validity,
  // broken down by category and command count, for every split ----
  std::ofstream preds_file;
  std::ostream *preds = nullptr;
  if (!cfg.dump_preds.empty()) {
    preds_file.open(cfg.dump_preds);
    if (!preds_file) throw std::runtime_error("cannot open " + cfg.dump_preds + " for writing");
    preds_file << "split\tcategory\tcmd_count\tintent\ttarget\tprediction\texact\tf1\tgrammar_ok\n";
    preds = &preds_file;
  }

  const struct { const char *name; const std::vector<Sample> *samples; } kEvalSplits[] = {
      {"val", &ds.val},
      {"seen_test", &ds.seen_test},
      {"unseen_test_i", &ds.unseen_test_i},
      {"unseen_test_ii", &ds.unseen_test_ii},
  };
  t0 = Clock::now();
  bool printed_examples = false;
  for (const auto &sp : kEvalSplits) {
    const int n_eval = std::min(cfg.eval_exact_n, static_cast<int>(sp.samples->size()));
    const std::vector<Sample> subset(sp.samples->begin(), sp.samples->begin() + n_eval);
    const net_eval::SplitReport rep =
        net_eval::evaluate_generation(&model, subset, vocab, sp.name, 220, preds);
    net_eval::print_report(std::cout, rep);
    if (!printed_examples && !subset.empty()) {
      printed_examples = true;
      for (int i = 0; i < std::min<int>(3, static_cast<int>(subset.size())); ++i) {
        const std::string pred = greedy_generate(&model, subset[i], vocab, 220);
        std::cout << "example_intent=" << subset[i].intent
                  << "\nexample_expected=" << subset[i].command << "\nexample_generated=" << pred
                  << "\n";
      }
    }
  }
  const double gen_sec = seconds_since(t0);
  std::cout << "generation_time_ms=" << gen_sec * 1000.0 << "\n"
            << "inference_time_ms=" << seconds_since(t_inf) * 1000.0 << "\n"
            << "total_time_ms=" << seconds_since(t_all) * 1000.0 << "\n";
  if (preds) std::cout << "wrote " << cfg.dump_preds << "\n";
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  Config cfg;
  if (!parse_args(argc, argv, &cfg)) {
    print_usage(argv[0]);
    return 1;
  }
  std::cout << std::fixed << std::setprecision(4);
  print_config(cfg);
  std::cout << "compiler=" << __VERSION__ << "\n";
#ifdef _OPENMP
  std::cout << "build_variant=" << BUILD_VARIANT << " openmp=1 omp_max_threads="
            << omp_get_max_threads() << "\n";
#else
  std::cout << "build_variant=" << BUILD_VARIANT << " openmp=0 omp_max_threads=1\n";
#endif

  try {
    return cfg.task == "net" ? run_net(cfg) : run_wifi(cfg);
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
