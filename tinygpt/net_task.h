// --task net: connectivity / routing / ACL command dataset (Option 2 of the
// Team 21 spec). Entities are name-based and fixed (no arbitrary IPs):
//
//   hosts:     app, db, dns, guest, pc, web
//   gateways:  gw, gw2            (only usable as the "via" target of route)
//   protocols: tcp, udp
//   ports:     22, 53, 80, 443, 5432   (udp is only ever paired with port 53;
//                                       every other port is tcp-only -- a
//                                       team-decision default, see
//                                       docs/option2-net-task.md)
//
// Output grammar (one or more commands, always ending in "commit;"):
//   link <A> <B>;                  A,B hosts, unordered (rendered A<B)
//   route <SRC> <DST> via <GW>;    SRC,DST hosts, GW gateway
//   allow <SRC> <DST> [<PROTO> <PORT>];
//   deny  <SRC> <DST> [<PROTO> <PORT>];
//
// Canonical order: link -> route -> allow -> deny, then alphabetical by
// (first entity, second entity, proto, port), omitted port/proto sorts
// before a present one.
#pragma once

#include <iosfwd>
#include <set>
#include <string>
#include <vector>

#include "data.h"

namespace net_task {

// ---- grammar ----
struct ParsedCommand {
  std::string kind;   // "link", "route", "allow", "deny"
  std::string a, b;   // link: sorted pair; route/allow/deny: SRC, DST
  std::string gw;     // route only
  std::string proto;  // allow/deny only, may be empty
  std::string port;   // allow/deny only, may be empty
};

// Strict grammar + entity-set parser for one full command string, e.g.
// "allow web db tcp 80; deny guest db; commit;". Returns false (and leaves
// *out unspecified) if the text does not exactly match the grammar above,
// use unknown entities, or does not end with "commit;".
bool parse_commands(const std::string &text, std::vector<ParsedCommand> *out);

// Loose split on ';', dropping "commit", used for order-insensitive
// command-set precision/recall/F1 even when `text` is not fully grammatical.
std::vector<std::string> split_commands_loose(const std::string &text);

bool is_canonical_order(const std::vector<ParsedCommand> &cmds);
bool has_allow_deny_contradiction(const std::vector<ParsedCommand> &cmds);

// ---- dataset ----
struct NetDataset {
  std::vector<Sample> train;              // train rule combos, seen templates
  std::vector<Sample> val;                // held out from the train distribution
  std::vector<Sample> seen_test;          // test rule combos, seen templates
  std::vector<Sample> unseen_test_i;      // train rule combos, unseen templates
  std::vector<Sample> unseen_test_ii;     // test rule combos, unseen templates

  // Split metadata, used by check_dataset() and available for inspection.
  std::set<int> train_atom_ids, test_atom_ids;
  std::set<std::string> seen_template_ids, unseen_template_ids;
};

// Builds the full dataset. `seed` controls the train/test atom split (which
// atoms are held out as "test rule combos") and the with-replacement sample
// draws, mirroring data.cc's wifi generator; the seen/unseen phrasing
// template partition is fixed (not seed-dependent), see docs. Throws
// std::runtime_error if a generated line would exceed kMaxLen.
NetDataset make_net_dataset(int seed, int train_n, int val_n, int seen_test_n,
                            int unseen_test_i_n, int unseen_test_ii_n);

// ---- automated verification (3.8 leak checks, grammar, max line length) ----
struct CheckReport {
  bool ok = true;
  std::vector<std::string> errors;
  size_t max_line_len = 0;
  std::string max_line_sample;  // the intent whose line attained max_line_len
  size_t n_total = 0;
};
CheckReport check_dataset(const NetDataset &ds);
void print_report(std::ostream &os, const CheckReport &r);

// Dumps every split to a TSV file (split, category, template_id, combo_id,
// intent, command) for manual inspection.
void dump_dataset(const NetDataset &ds, const std::string &path);

}  // namespace net_task
