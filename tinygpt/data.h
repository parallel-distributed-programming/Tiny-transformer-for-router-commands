// Synthetic "router intent -> command" dataset (same generator as app.cc),
// character vocabulary, and padded mini-batches.
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

constexpr int kPadId = 0;
constexpr int kMaxLen = 256;  // longest line, including the final '\n'

struct Sample {
  std::string intent;
  std::string command;
  std::string line;  // "[INTENT] <intent> [CMD] <command>\n"

  // Metadata used by --task net only (left at their defaults, and ignored,
  // by the --task wifi generator in data.cc).
  char category = '\0';       // 'T','P','C','N','M'
  std::string template_id;    // phrasing template id(s), e.g. "link.T0" or "M2.0+link.T0,allow_port.P1"
  std::string combo_id;       // sorted atom ids of the target commands, e.g. "12,45"
};

struct Vocab {
  std::vector<char> id_to_char;            // id 0 = padding
  std::unordered_map<char, int> char_to_id;
  // When true, encode() raises on a character outside the vocabulary instead
  // of silently dropping it (see build_fixed_vocab()). --task wifi keeps the
  // old build_vocab()/encode() behavior (strict=false) so its results do not
  // change.
  bool strict = false;
  int size() const { return static_cast<int>(id_to_char.size()); }
};

// One encoded line. Characters ids[cmd_start .. end) are the ones we learn to predict.
struct Example {
  std::vector<int> ids;
  int cmd_start;
};

// A mini-batch of B lines, right-padded to the longest line (T characters).
//   tokens [b*T + t]  : character t of line b (kPadId after the end)
//   targets[b*T + t]  : the character that should follow position t, or -1
//                       when position t is not trained (prompt part / padding)
struct Batch {
  int B = 0, T = 0;
  std::vector<int> tokens;
  std::vector<int> targets;
  int n_targets = 0;
};

std::vector<Sample> make_dataset(int n, int seed, bool test_split);
Vocab build_vocab(const std::vector<Sample> &samples);
// Fixed, data-independent vocabulary for --task net: printable ASCII 32..126
// plus '\n', in that order, after the id-0 padding slot. Deterministic.
Vocab build_fixed_vocab();
// Throws std::runtime_error if `v.strict` and `s` contains a character not in
// `v` (only build_fixed_vocab() sets strict=true, so --task wifi is unaffected).
std::vector<int> encode(const std::string &s, const Vocab &v);
std::vector<Example> encode_dataset(const std::vector<Sample> &samples, const Vocab &v);
Batch make_batch(const std::vector<const Example *> &examples);
std::string prompt_of(const Sample &s);  // "[INTENT] <intent> [CMD] "
