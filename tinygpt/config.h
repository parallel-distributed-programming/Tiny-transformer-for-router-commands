// Run-time configuration (command-line options).
#pragma once

#include <string>

struct Config {
  // ---- task ----
  std::string task = "wifi";  // "wifi" (original router settings) or "net" (Option 2)

  // ---- data (same meaning as app.cc for --task wifi) ----
  int train_samples = 12000;  // training lines drawn (with replacement) from 460 settings
  int test_samples = 600;     // test lines drawn from the 116 held-out settings
  int eval_exact_n = 600;     // test lines used for greedy generation (exact match)

  // ---- --task net only: sizes of the splits not covered above ----
  int net_val_samples = 1000;          // held out from the train distribution
  int net_unseen_test_i_samples = 600;  // train rule combos, unseen phrasing
  int net_unseen_test_ii_samples = 600; // test rule combos, unseen phrasing
  // (test_samples/eval_exact_n above are reused as the Seen-Test split size)

  // ---- --task net only: data inspection / verification, then exit ----
  std::string dump_data;  // write the generated net dataset (all splits) to this TSV file
  bool check_data = false;  // run the leak/grammar/max-length checks on the net dataset
  std::string dump_preds;   // write generated predictions vs. targets to this file

  // ---- training ----
  int steps = 12000;          // number of training lines (one line = one step, as in app.cc)
  int batch = 8;              // lines per weight update
  float lr = 0.3f;            // peak learning rate
  float momentum = 0.9f;      // SGD momentum
  int warmup = 100;           // linear warm-up, in weight updates
  bool cosine = true;         // cosine decay to 0 after warm-up
  float clip_norm = 5.0f;     // global gradient-norm clipping

  // ---- model ----
  int n_layer = 2;
  int n_head = 4;
  int d_model = 64;
  int d_ff = 256;

  int seed = 42;
  int print_every = 1000;     // in training lines

  // ---- weights file (for inference-only runs) ----
  std::string save_weights;   // after training, write the weights here
  std::string load_weights;   // read the weights from here and skip training
};

bool parse_args(int argc, char **argv, Config *cfg);
void print_usage(const char *prog);
void print_config(const Config &cfg);
