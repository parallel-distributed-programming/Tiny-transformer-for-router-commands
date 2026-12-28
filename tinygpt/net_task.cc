#include "net_task.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>

namespace net_task {
namespace {

const std::vector<std::string> kHosts = {"app", "db", "dns", "guest", "pc", "web"};
const std::vector<std::string> kGateways = {"gw", "gw2"};
const std::vector<std::string> kPorts = {"22", "53", "80", "443", "5432"};

bool is_host(const std::string &s) {
  return std::find(kHosts.begin(), kHosts.end(), s) != kHosts.end();
}
bool is_gateway(const std::string &s) {
  return std::find(kGateways.begin(), kGateways.end(), s) != kGateways.end();
}
bool is_port(const std::string &s) {
  return std::find(kPorts.begin(), kPorts.end(), s) != kPorts.end();
}
bool is_proto(const std::string &s) { return s == "tcp" || s == "udp"; }

// ---- atoms: one fully-instantiated command ----
struct Atom {
  int id = -1;
  std::string kind;   // "link", "route", "allow", "deny"
  std::string a, b;   // link: unordered pair as given; route/allow/deny: SRC, DST
  std::string gw;      // route only
  std::string proto;   // allow/deny only, may be empty
  std::string port;    // allow/deny only, may be empty
};

std::vector<Atom> build_all_atoms() {
  std::vector<Atom> atoms;
  for (size_t i = 0; i < kHosts.size(); ++i)
    for (size_t j = i + 1; j < kHosts.size(); ++j) {
      Atom at; at.kind = "link"; at.a = kHosts[i]; at.b = kHosts[j];
      atoms.push_back(at);
    }
  for (const auto &src : kHosts)
    for (const auto &dst : kHosts) {
      if (src == dst) continue;
      for (const auto &gw : kGateways) {
        Atom at; at.kind = "route"; at.a = src; at.b = dst; at.gw = gw;
        atoms.push_back(at);
      }
    }
  for (const std::string &kind : {std::string("allow"), std::string("deny")})
    for (const auto &src : kHosts)
      for (const auto &dst : kHosts) {
        if (src == dst) continue;
        { Atom at; at.kind = kind; at.a = src; at.b = dst; atoms.push_back(at); }
        for (const auto &port : kPorts) {
          Atom at; at.kind = kind; at.a = src; at.b = dst; at.port = port; at.proto = "tcp";
          atoms.push_back(at);
          if (port == "53") {
            Atom at2 = at; at2.proto = "udp";
            atoms.push_back(at2);
          }
        }
      }
  for (int i = 0; i < static_cast<int>(atoms.size()); ++i) atoms[i].id = i;
  return atoms;
}

std::string pattern_name(const Atom &at) {
  if (at.kind == "link") return "link";
  if (at.kind == "route") return "route";
  return at.kind + (at.port.empty() ? "_noport" : "_port");
}

int kind_rank(const std::string &k) {
  if (k == "link") return 0;
  if (k == "route") return 1;
  if (k == "allow") return 2;
  return 3;  // deny
}

std::string render_atom(const Atom &at) {
  std::ostringstream ss;
  if (at.kind == "link") {
    std::string x = at.a, y = at.b;
    if (y < x) std::swap(x, y);
    ss << "link " << x << " " << y << ";";
  } else if (at.kind == "route") {
    ss << "route " << at.a << " " << at.b << " via " << at.gw << ";";
  } else {
    ss << at.kind << " " << at.a << " " << at.b;
    if (!at.proto.empty()) ss << " " << at.proto << " " << at.port;
    ss << ";";
  }
  return ss.str();
}

bool atom_less(const Atom &x, const Atom &y) {
  const int rx = kind_rank(x.kind), ry = kind_rank(y.kind);
  if (rx != ry) return rx < ry;
  std::string xa = x.a, xb = x.b, ya = y.a, yb = y.b;
  if (x.kind == "link" && xb < xa) std::swap(xa, xb);
  if (y.kind == "link" && yb < ya) std::swap(ya, yb);
  if (xa != ya) return xa < ya;
  if (xb != yb) return xb < yb;
  if (x.proto.empty() != y.proto.empty()) return x.proto.empty();
  if (x.proto != y.proto) return x.proto < y.proto;
  const int xp = x.port.empty() ? 0 : std::stoi(x.port);
  const int yp = y.port.empty() ? 0 : std::stoi(y.port);
  if (xp != yp) return xp < yp;
  return x.gw < y.gw;
}

std::string combo_id_of(std::vector<Atom> chosen) {
  std::vector<int> ids;
  for (const auto &a : chosen) ids.push_back(a.id);
  std::sort(ids.begin(), ids.end());
  std::ostringstream ss;
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i) ss << ",";
    ss << ids[i];
  }
  return ss.str();
}

std::string render_commands(std::vector<Atom> chosen) {
  std::sort(chosen.begin(), chosen.end(), atom_less);
  std::ostringstream ss;
  for (const auto &a : chosen) ss << render_atom(a) << " ";
  ss << "commit;";
  return ss.str();
}

// same (SRC,DST,PROTO,PORT) with opposite allow/deny kind, or an identical
// atom twice, or two routes that disagree about the same (SRC,DST) pair.
bool conflicts(const std::vector<Atom> &chosen, const Atom &cand) {
  auto key = [](const Atom &x) { return x.a + "|" + x.b + "|" + x.proto + "|" + x.port; };
  for (const auto &c : chosen) {
    if (c.id == cand.id) return true;
    if (c.kind == "route" && cand.kind == "route" && c.a == cand.a && c.b == cand.b) return true;
    const bool c_ad = c.kind == "allow" || c.kind == "deny";
    const bool cand_ad = cand.kind == "allow" || cand.kind == "deny";
    if (c_ad && cand_ad && c.kind != cand.kind && key(c) == key(cand)) return true;
  }
  return false;
}

// ---- phrasing templates ----
struct Tmpl {
  std::string id;
  char category;        // 'T', 'P', 'C'
  std::string pattern;   // pattern_name()
  std::string text;      // placeholders {A} {B} {GW} {PROTO} {PORT}
  bool mentions_proto;   // only meaningful for *_port patterns
  bool unseen;           // held out of Train/Val/Seen-Test
};

struct Joiner {
  std::string id;
  int k;             // 2 or 3 sub-commands
  std::string text;  // placeholders {0} {1} {2}
  bool unseen;
};

void add_group(std::vector<Tmpl> *out, char category, const std::string &pattern,
               const std::vector<std::pair<std::string, bool>> &texts) {
  for (size_t i = 0; i < texts.size(); ++i) {
    Tmpl t;
    t.id = pattern + "." + category + std::to_string(i);
    t.category = category;
    t.pattern = pattern;
    t.text = texts[i].first;
    t.mentions_proto = texts[i].second;
    t.unseen = (i + 1 == texts.size());  // last of the group is held out
    out->push_back(t);
  }
}

const std::vector<Tmpl> &all_templates() {
  static const std::vector<Tmpl> templates = [] {
    std::vector<Tmpl> v;
    add_group(&v, 'T', "link", {
        {"connect host {A} and host {B}", false},
        {"connect {A} and {B}", false},
        {"set up a link between {A} and {B}", false},
        {"establish a link from {A} to {B}", false},
    });
    add_group(&v, 'P', "link", {
        {"please make {A} and {B} able to talk to each other", false},
        {"make sure {A} and {B} can reach each other", false},
        {"{A} and {B} should be connected", false},
        {"i would like {A} and {B} to be linked together", false},
    });
    add_group(&v, 'C', "link", {
        {"can u connect {A} and {B} pls", false},
        {"hook up {A} and {B}", false},
        {"connect {A} and {B} already", false},
        {"plz link {A} and {B} for me", false},
    });

    add_group(&v, 'T', "route", {
        {"route traffic from {A} to {B} via {GW}", false},
        {"route {A} to {B} via {GW}", false},
        {"send {A} to {B} traffic through {GW}", false},
        {"direct {A} to {B} packets via {GW}", false},
    });
    add_group(&v, 'P', "route", {
        {"traffic from {A} to {B} should go through {GW}", false},
        {"make {A} to {B} traffic pass through {GW}", false},
        {"{A} should reach {B} by way of {GW}", false},
        {"path from {A} to {B} should use {GW}", false},
    });
    add_group(&v, 'C', "route", {
        {"send {A} to {B} stuff through {GW} pls", false},
        {"route {A} to {B} via {GW} already", false},
        {"just send {A} to {B} traffic through {GW}", false},
        {"can u route {A} to {B} via {GW}", false},
    });

    add_group(&v, 'T', "allow_noport", {
        {"let {A} reach {B}", false},
        {"allow {A} to access {B}", false},
        {"{A} should be allowed to reach {B}", false},
        {"give {A} access to {B}", false},
    });
    add_group(&v, 'P', "allow_noport", {
        {"i want {A} allowed to reach {B}", false},
        {"{A} needs permission to reach {B}", false},
        {"please allow {A} to talk to {B}", false},
        {"make it so {A} can reach {B}", false},
    });
    add_group(&v, 'C', "allow_noport", {
        {"let {A} talk to {B}", false},
        {"can u let {A} reach {B} pls", false},
        {"let {A} hit {B} already", false},
        {"{A} should be able to get to {B} now", false},
    });

    add_group(&v, 'T', "deny_noport", {
        {"block {A} from reaching {B}", false},
        {"deny {A} access to {B}", false},
        {"{A} should not be allowed to reach {B}", false},
        {"cut off {A} from {B}", false},
    });
    add_group(&v, 'P', "deny_noport", {
        {"prevent {A} from accessing {B}", false},
        {"make sure {A} cannot reach {B}", false},
        {"{A} must be blocked from {B}", false},
        {"{A} should have no access to {B}", false},
    });
    add_group(&v, 'C', "deny_noport", {
        {"dont let {A} get to {B}", false},
        {"block {A} from {B} pls", false},
        {"{A} should never reach {B}", false},
        {"keep {A} away from {B}", false},
    });

    add_group(&v, 'T', "allow_port", {
        {"allow {A} to access {B} on port {PORT}", false},
        {"let {A} reach {B} on port {PORT}", false},
        {"allow {A} to access {B} on {PROTO} port {PORT}", true},
        {"let {A} reach {B} over {PROTO} on port {PORT}", true},
        {"open port {PORT} from {A} to {B} using {PROTO}", true},
    });
    add_group(&v, 'P', "allow_port", {
        {"i want {A} allowed to reach {B} on port {PORT}", false},
        {"please allow {A} to talk to {B} on port {PORT}", false},
        {"{A} should reach {B} using {PROTO} on port {PORT}", true},
        {"{A} needs access to {B} over {PROTO} port {PORT}", true},
        {"grant {A} access to {B} on {PROTO} port {PORT}", true},
    });
    add_group(&v, 'C', "allow_port", {
        {"let {A} talk to {B} on {PORT}", false},
        {"let {A} talk to {B} on port {PORT}", false},
        {"can {A} hit {B} on {PROTO} port {PORT} pls", true},
        {"let {A} reach {B} on {PROTO} {PORT} already", true},
        {"plz open {PROTO} port {PORT} so {A} can reach {B}", true},
    });

    add_group(&v, 'T', "deny_port", {
        {"block {A} from reaching {B} on port {PORT}", false},
        {"deny {A} access to {B} on port {PORT}", false},
        {"block {A} from reaching {B} on {PROTO} port {PORT}", true},
        {"deny {A} access to {B} over {PROTO} port {PORT}", true},
        {"close {PROTO} port {PORT} from {A} to {B}", true},
    });
    add_group(&v, 'P', "deny_port", {
        {"prevent {A} from accessing {B} on port {PORT}", false},
        {"make sure {A} cannot reach {B} on port {PORT}", false},
        {"{A} must be blocked from {B} on {PROTO} port {PORT}", true},
        {"{A} gets no access to {B} on {PROTO} port {PORT}", true},
        {"cut {A} off from {B} on {PROTO} port {PORT}", true},
    });
    add_group(&v, 'C', "deny_port", {
        {"block {A} from {B} on port {PORT} pls", false},
        {"dont let {A} get to {B} on port {PORT}", false},
        {"block {A} from {B} on {PROTO} port {PORT} already", true},
        {"keep {A} away from {B} on {PROTO} {PORT}", true},
        {"plz close {PROTO} port {PORT} for {A} to {B}", true},
    });
    return v;
  }();
  return templates;
}

const std::vector<Joiner> &all_joiners() {
  static const std::vector<Joiner> joiners = [] {
    std::vector<Joiner> v;
    const std::vector<std::string> j2 = {"{0}, and {1}", "{0} and {1}", "{0}; also {1}",
                                          "{0}, {1}"};
    for (size_t i = 0; i < j2.size(); ++i)
      v.push_back({"M2." + std::to_string(i), 2, j2[i], i + 1 == j2.size()});
    const std::vector<std::string> j3 = {"{0}, {1}, and {2}", "{0}; {1}; {2}",
                                          "{0}, {1} and {2}", "{0}, {1}, {2}"};
    for (size_t i = 0; i < j3.size(); ++i)
      v.push_back({"M3." + std::to_string(i), 3, j3[i], i + 1 == j3.size()});
    return v;
  }();
  return joiners;
}

std::string substitute(const std::string &text, const std::map<std::string, std::string> &vals,
                       std::vector<std::pair<int, int>> *spans) {
  std::string out;
  if (spans) spans->clear();
  size_t i = 0;
  while (i < text.size()) {
    if (text[i] == '{') {
      const size_t j = text.find('}', i);
      const std::string key = text.substr(i + 1, j - i - 1);
      const auto it = vals.find(key);
      const std::string &val = it->second;
      const size_t start = out.size();
      out += val;
      if (spans) spans->push_back({static_cast<int>(start), static_cast<int>(out.size())});
      i = j + 1;
    } else {
      out.push_back(text[i]);
      ++i;
    }
  }
  return out;
}

std::string render_phrase(const Tmpl &t, const Atom &at, std::mt19937 &rng,
                          std::vector<std::pair<int, int>> *spans) {
  std::string A = at.a, B = at.b;
  if (at.kind == "link" && (rng() & 1)) std::swap(A, B);
  std::map<std::string, std::string> vals{
      {"A", A}, {"B", B}, {"GW", at.gw}, {"PROTO", at.proto}, {"PORT", at.port}};
  return substitute(t.text, vals, spans);
}

// Mutates `text` in place with up to `n` character-level typos (delete,
// duplicate or transpose a letter), never touching a protected span (the
// entity/port substitutions), and keeps `spans` valid across edits.
std::string apply_typos(std::string text, std::vector<std::pair<int, int>> spans, int n,
                        std::mt19937 &rng) {
  auto is_protected = [&](int pos) {
    for (const auto &sp : spans)
      if (pos >= sp.first && pos < sp.second) return true;
    return false;
  };
  int applied = 0, attempts = 0;
  while (applied < n && attempts < 30) {
    ++attempts;
    std::vector<int> candidates;
    for (int i = 0; i < static_cast<int>(text.size()); ++i)
      if (std::isalpha(static_cast<unsigned char>(text[i])) && !is_protected(i))
        candidates.push_back(i);
    if (candidates.empty()) break;
    const int pos = candidates[rng() % candidates.size()];
    const int op = static_cast<int>(rng() % 3);
    int delta = 0;
    if (op == 0 && text.size() > 1) {
      text.erase(text.begin() + pos);
      delta = -1;
    } else if (op == 1) {
      text.insert(text.begin() + pos, text[pos]);
      delta = 1;
    } else if (pos + 1 < static_cast<int>(text.size()) &&
               std::isalpha(static_cast<unsigned char>(text[pos + 1])) &&
               !is_protected(pos + 1)) {
      std::swap(text[pos], text[pos + 1]);
    } else {
      continue;
    }
    if (delta != 0)
      for (auto &sp : spans) {
        if (sp.first > pos) sp.first += delta;
        if (sp.second > pos) sp.second += delta;
      }
    ++applied;
  }
  return text;
}

// ---- template selection ----
struct TemplateIndex {
  // key: pattern + "|" + category -> indices into all_templates()
  std::map<std::string, std::vector<int>> by_group;
  explicit TemplateIndex() {
    const auto &ts = all_templates();
    for (int i = 0; i < static_cast<int>(ts.size()); ++i)
      by_group[ts[i].pattern + "|" + std::string(1, ts[i].category)].push_back(i);
  }
  const Tmpl *pick(const std::string &pattern, char category, bool need_proto_word, bool seen,
                   std::mt19937 &rng) const {
    const auto it = by_group.find(pattern + "|" + std::string(1, category));
    if (it == by_group.end()) throw std::runtime_error("net_task: no templates for " + pattern);
    const auto &ts = all_templates();
    std::vector<int> elig;
    for (int idx : it->second) {
      const Tmpl &t = ts[idx];
      if (t.unseen != !seen) continue;
      if (need_proto_word && !t.mentions_proto) continue;
      elig.push_back(idx);
    }
    if (elig.empty())
      throw std::runtime_error("net_task: no eligible template for " + pattern);
    return &ts[elig[rng() % elig.size()]];
  }
};

const Joiner *pick_joiner(int k, bool seen, std::mt19937 &rng) {
  const auto &js = all_joiners();
  std::vector<int> elig;
  for (int i = 0; i < static_cast<int>(js.size()); ++i)
    if (js[i].k == k && js[i].unseen == !seen) elig.push_back(i);
  if (elig.empty()) throw std::runtime_error("net_task: no eligible joiner");
  return &js[elig[rng() % elig.size()]];
}

std::string render_joiner(const Joiner &j, const std::vector<std::string> &sub) {
  std::map<std::string, std::string> vals;
  for (size_t i = 0; i < sub.size(); ++i) vals[std::to_string(i)] = sub[i];
  return substitute(j.text, vals, nullptr);
}

void check_len(const Sample &s) {
  if (s.line.size() > static_cast<size_t>(kMaxLen))
    throw std::runtime_error("net_task: generated line exceeds kMaxLen=" +
                              std::to_string(kMaxLen) + " (" + std::to_string(s.line.size()) +
                              " chars): " + s.intent);
}

Sample finish_sample(std::string intent, std::vector<Atom> atoms, char category,
                     std::string template_id) {
  Sample s;
  s.intent = std::move(intent);
  s.command = render_commands(atoms);
  s.line = "[INTENT] " + s.intent + " [CMD] " + s.command + "\n";
  s.category = category;
  s.template_id = std::move(template_id);
  s.combo_id = combo_id_of(std::move(atoms));
  check_len(s);
  if (s.intent.find("[CMD]") != std::string::npos)
    throw std::runtime_error("net_task: request accidentally contains '[CMD]': " + s.intent);
  return s;
}

Sample make_single_sample(const Atom &atom, char category, bool seen, std::mt19937 &rng,
                          const TemplateIndex &idx) {
  const char base_cat = category == 'N' ? "TPC"[rng() % 3] : category;
  const bool need_proto = atom.proto == "udp";
  const Tmpl *t = idx.pick(pattern_name(atom), base_cat, need_proto, seen, rng);
  std::vector<std::pair<int, int>> spans;
  std::string phrase = render_phrase(*t, atom, rng, &spans);
  if (category == 'N') phrase = apply_typos(phrase, spans, 1 + static_cast<int>(rng() % 2), rng);
  return finish_sample(phrase, {atom}, category, t->id);
}

Sample make_m_sample(const std::vector<Atom> &atoms, bool seen, std::mt19937 &rng,
                     const TemplateIndex &idx) {
  std::vector<std::string> sub;
  std::ostringstream ids;
  for (size_t i = 0; i < atoms.size(); ++i) {
    const Atom &atom = atoms[i];
    const char base_cat = "TPC"[rng() % 3];
    const bool need_proto = atom.proto == "udp";
    const Tmpl *t = idx.pick(pattern_name(atom), base_cat, need_proto, seen, rng);
    std::vector<std::pair<int, int>> spans;
    std::string phrase = render_phrase(*t, atom, rng, &spans);
    if (rng() & 1) phrase = apply_typos(phrase, spans, 1, rng);
    sub.push_back(phrase);
    if (i) ids << ",";
    ids << t->id;
  }
  const Joiner *j = pick_joiner(static_cast<int>(atoms.size()), seen, rng);
  const std::string request = render_joiner(*j, sub);
  return finish_sample(request, atoms, 'M', j->id + "+" + ids.str());
}

// Draws one sample for `category` whose rule combo is a "train combo" (every
// atom in train_pool) or a "test combo" (at least one atom from test_pool),
// using templates from the seen or unseen pool, retrying on atom conflicts.
Sample draw_sample(char category, bool test_combo, bool seen_templates, std::mt19937 &rng,
                   const std::vector<Atom> &train_pool, const std::vector<Atom> &test_pool,
                   const TemplateIndex &idx) {
  const int k = category == 'M' ? 2 + static_cast<int>(rng() % 2) : 1;
  for (int attempt = 0; attempt < 200; ++attempt) {
    std::vector<Atom> chosen;
    bool ok = true;
    for (int i = 0; i < k; ++i) {
      const bool draw_from_test = test_combo && (i == 0 || (rng() % 2));
      const std::vector<Atom> &pool = draw_from_test ? test_pool : train_pool;
      const Atom &cand = pool[rng() % pool.size()];
      if (conflicts(chosen, cand)) { ok = false; break; }
      chosen.push_back(cand);
    }
    if (!ok) continue;
    if (test_combo) {
      const bool has_test = std::any_of(chosen.begin(), chosen.end(), [&](const Atom &a) {
        return std::find_if(test_pool.begin(), test_pool.end(), [&](const Atom &t) {
                 return t.id == a.id;
               }) != test_pool.end();
      });
      if (!has_test) continue;
    }
    if (k == 1) return make_single_sample(chosen[0], category, seen_templates, rng, idx);
    return make_m_sample(chosen, seen_templates, rng, idx);
  }
  throw std::runtime_error("net_task: could not draw a non-conflicting rule combo");
}

const std::vector<char> kCatCycle = {'T', 'P', 'C', 'N', 'M'};

std::vector<Sample> generate_split(int count, bool test_combo, bool seen_templates,
                                   std::mt19937 &rng, const std::vector<Atom> &train_pool,
                                   const std::vector<Atom> &test_pool, const TemplateIndex &idx,
                                   std::set<std::string> *used_elsewhere) {
  std::vector<Sample> out;
  out.reserve(count);
  for (int i = 0; i < count; ++i) {
    const char category = kCatCycle[i % kCatCycle.size()];
    Sample s;
    for (int attempt = 0; attempt < 500; ++attempt) {
      s = draw_sample(category, test_combo, seen_templates, rng, train_pool, test_pool, idx);
      if (!used_elsewhere->count(s.line)) break;
    }
    out.push_back(s);
  }
  return out;
}

}  // namespace

bool parse_commands(const std::string &text, std::vector<ParsedCommand> *out) {
  out->clear();
  std::istringstream iss(text);
  std::vector<std::string> toks{std::istream_iterator<std::string>(iss),
                                std::istream_iterator<std::string>()};
  auto strip_semi = [](const std::string &s, bool *ok) -> std::string {
    if (!s.empty() && s.back() == ';') { *ok = true; return s.substr(0, s.size() - 1); }
    *ok = false;
    return s;
  };
  size_t i = 0;
  while (i < toks.size()) {
    const std::string &kw = toks[i];
    if (kw == "commit;") return i + 1 == toks.size();
    if (kw == "link") {
      if (i + 2 >= toks.size()) return false;
      bool ok = false;
      const std::string a = toks[i + 1];
      const std::string b = strip_semi(toks[i + 2], &ok);
      if (!ok || !is_host(a) || !is_host(b) || a == b) return false;
      out->push_back({"link", a, b, "", "", ""});
      i += 3;
    } else if (kw == "route") {
      if (i + 4 >= toks.size() || toks[i + 3] != "via") return false;
      bool ok = false;
      const std::string a = toks[i + 1], b = toks[i + 2];
      const std::string gw = strip_semi(toks[i + 4], &ok);
      if (!ok || !is_host(a) || !is_host(b) || a == b || !is_gateway(gw)) return false;
      out->push_back({"route", a, b, gw, "", ""});
      i += 5;
    } else if (kw == "allow" || kw == "deny") {
      if (i + 2 >= toks.size()) return false;
      const std::string a = toks[i + 1];
      bool ok = false;
      const std::string b = strip_semi(toks[i + 2], &ok);
      if (ok) {
        if (!is_host(a) || !is_host(b) || a == b) return false;
        out->push_back({kw, a, b, "", "", ""});
        i += 3;
      } else {
        if (i + 4 >= toks.size()) return false;
        const std::string b2 = toks[i + 2];
        const std::string proto = toks[i + 3];
        bool ok2 = false;
        const std::string port = strip_semi(toks[i + 4], &ok2);
        if (!ok2 || !is_host(a) || !is_host(b2) || a == b2 || !is_proto(proto) || !is_port(port))
          return false;
        out->push_back({kw, a, b2, "", proto, port});
        i += 5;
      }
    } else {
      return false;
    }
  }
  return false;  // no "commit;" found
}

std::vector<std::string> split_commands_loose(const std::string &text) {
  std::vector<std::string> parts;
  std::istringstream iss(text);
  std::string seg;
  while (std::getline(iss, seg, ';')) {
    const size_t b = seg.find_first_not_of(" \t");
    if (b == std::string::npos) continue;
    const size_t e = seg.find_last_not_of(" \t");
    std::string piece = seg.substr(b, e - b + 1);
    if (piece == "commit") continue;
    parts.push_back(piece);
  }
  return parts;
}

bool is_canonical_order(const std::vector<ParsedCommand> &cmds) {
  for (size_t i = 1; i < cmds.size(); ++i) {
    Atom x, y;
    x.kind = cmds[i - 1].kind; x.a = cmds[i - 1].a; x.b = cmds[i - 1].b;
    x.proto = cmds[i - 1].proto; x.port = cmds[i - 1].port; x.gw = cmds[i - 1].gw;
    y.kind = cmds[i].kind; y.a = cmds[i].a; y.b = cmds[i].b;
    y.proto = cmds[i].proto; y.port = cmds[i].port; y.gw = cmds[i].gw;
    if (atom_less(y, x)) return false;  // y should not sort strictly before x
  }
  return true;
}

bool has_allow_deny_contradiction(const std::vector<ParsedCommand> &cmds) {
  std::map<std::string, std::string> seen;  // (SRC,DST,PROTO,PORT) -> kind
  for (const auto &c : cmds) {
    if (c.kind != "allow" && c.kind != "deny") continue;
    const std::string key = c.a + "|" + c.b + "|" + c.proto + "|" + c.port;
    auto it = seen.find(key);
    if (it != seen.end() && it->second != c.kind) return true;
    seen[key] = c.kind;
  }
  return false;
}

NetDataset make_net_dataset(int seed, int train_n, int val_n, int seen_test_n,
                            int unseen_test_i_n, int unseen_test_ii_n) {
  const std::vector<Atom> all_atoms = build_all_atoms();
  std::vector<Atom> shuffled = all_atoms;
  std::mt19937 split_rng(static_cast<unsigned>(seed) + 90001u);
  std::shuffle(shuffled.begin(), shuffled.end(), split_rng);
  const size_t n_test = std::max<size_t>(1, shuffled.size() / 5);  // ~20% held out as test atoms
  std::vector<Atom> test_pool(shuffled.begin(), shuffled.begin() + n_test);
  std::vector<Atom> train_pool(shuffled.begin() + n_test, shuffled.end());

  NetDataset ds;
  for (const auto &a : train_pool) ds.train_atom_ids.insert(a.id);
  for (const auto &a : test_pool) ds.test_atom_ids.insert(a.id);
  for (const auto &t : all_templates())
    (t.unseen ? ds.unseen_template_ids : ds.seen_template_ids).insert(t.id);
  for (const auto &j : all_joiners())
    (j.unseen ? ds.unseen_template_ids : ds.seen_template_ids).insert(j.id);

  const TemplateIndex idx;
  std::mt19937 rng(static_cast<unsigned>(seed) + 123456u);
  std::set<std::string> used;

  ds.train = generate_split(train_n, /*test_combo=*/false, /*seen=*/true, rng, train_pool,
                            test_pool, idx, &used);
  for (const auto &s : ds.train) used.insert(s.line);
  ds.val = generate_split(val_n, false, true, rng, train_pool, test_pool, idx, &used);
  for (const auto &s : ds.val) used.insert(s.line);
  ds.seen_test = generate_split(seen_test_n, true, true, rng, train_pool, test_pool, idx, &used);
  for (const auto &s : ds.seen_test) used.insert(s.line);
  ds.unseen_test_i =
      generate_split(unseen_test_i_n, false, false, rng, train_pool, test_pool, idx, &used);
  for (const auto &s : ds.unseen_test_i) used.insert(s.line);
  ds.unseen_test_ii =
      generate_split(unseen_test_ii_n, true, false, rng, train_pool, test_pool, idx, &used);
  return ds;
}

namespace {

std::set<std::string> template_ids_of(const Sample &s) {
  std::set<std::string> ids;
  std::string cur;
  for (char c : s.template_id) {
    if (c == '+' || c == ',') { if (!cur.empty()) ids.insert(cur); cur.clear(); }
    else cur.push_back(c);
  }
  if (!cur.empty()) ids.insert(cur);
  return ids;
}

std::set<int> atom_ids_of(const Sample &s) {
  std::set<int> ids;
  std::string cur;
  for (char c : s.combo_id) {
    if (c == ',') { if (!cur.empty()) ids.insert(std::stoi(cur)); cur.clear(); }
    else cur.push_back(c);
  }
  if (!cur.empty()) ids.insert(std::stoi(cur));
  return ids;
}

void check_grammar_of_split(const std::vector<Sample> &samples, const char *split_name,
                            CheckReport *r) {
  for (const auto &s : samples) {
    std::vector<ParsedCommand> cmds;
    if (!parse_commands(s.command, &cmds)) {
      r->errors.push_back(std::string(split_name) + ": target fails grammar: " + s.command);
      r->ok = false;
      continue;
    }
    if (cmds.empty() || cmds.size() > 3) {
      r->errors.push_back(std::string(split_name) + ": command count " +
                          std::to_string(cmds.size()) + " outside [1,3]: " + s.command);
      r->ok = false;
    }
    if (!is_canonical_order(cmds)) {
      r->errors.push_back(std::string(split_name) + ": not in canonical order: " + s.command);
      r->ok = false;
    }
    if (has_allow_deny_contradiction(cmds)) {
      r->errors.push_back(std::string(split_name) + ": allow/deny contradiction: " + s.command);
      r->ok = false;
    }
    if (s.intent.find("[CMD]") != std::string::npos) {
      r->errors.push_back(std::string(split_name) + ": request contains '[CMD]': " + s.intent);
      r->ok = false;
    }
  }
}

}  // namespace

CheckReport check_dataset(const NetDataset &ds) {
  CheckReport r;
  const std::vector<std::pair<const char *, const std::vector<Sample> *>> splits = {
      {"train", &ds.train},
      {"val", &ds.val},
      {"seen_test", &ds.seen_test},
      {"unseen_test_i", &ds.unseen_test_i},
      {"unseen_test_ii", &ds.unseen_test_ii},
  };

  // grammar / canonical order / contradiction / "[CMD]" leak, and max length
  for (const auto &[name, samples] : splits) {
    check_grammar_of_split(*samples, name, &r);
    for (const auto &s : *samples) {
      r.n_total++;
      if (s.line.size() > r.max_line_len) { r.max_line_len = s.line.size(); r.max_line_sample = s.intent; }
    }
  }
  if (r.max_line_len > static_cast<size_t>(kMaxLen)) {
    r.errors.push_back("max line length " + std::to_string(r.max_line_len) + " exceeds kMaxLen=" +
                       std::to_string(kMaxLen));
    r.ok = false;
  }

  // identical request string across splits, and request -> two different targets
  std::map<std::string, std::string> intent_to_split, intent_to_command;
  for (const auto &[name, samples] : splits) {
    for (const auto &s : *samples) {
      const auto it = intent_to_split.find(s.intent);
      if (it != intent_to_split.end() && it->second != name) {
        r.errors.push_back("identical request string in both '" + it->second + "' and '" +
                           std::string(name) + "': " + s.intent);
        r.ok = false;
      } else {
        intent_to_split[s.intent] = name;
      }
      const auto cit = intent_to_command.find(s.intent);
      if (cit != intent_to_command.end() && cit->second != s.command) {
        r.errors.push_back("request maps to two different targets: " + s.intent);
        r.ok = false;
      } else {
        intent_to_command[s.intent] = s.command;
      }
    }
  }

  // unseen templates must never appear in train/val/seen_test
  for (const auto *samples : {&ds.train, &ds.val, &ds.seen_test}) {
    for (const auto &s : *samples) {
      for (const auto &id : template_ids_of(s)) {
        if (ds.unseen_template_ids.count(id)) {
          r.errors.push_back("unseen template '" + id + "' leaked into a seen split: " + s.intent);
          r.ok = false;
        }
      }
    }
  }
  // unseen-test splits must use only unseen templates
  for (const auto *samples : {&ds.unseen_test_i, &ds.unseen_test_ii}) {
    for (const auto &s : *samples) {
      for (const auto &id : template_ids_of(s)) {
        if (ds.seen_template_ids.count(id)) {
          r.errors.push_back("seen template '" + id + "' leaked into an unseen-test split: " +
                             s.intent);
          r.ok = false;
        }
      }
    }
  }

  // test rule combos (any test atom) must never appear in train/val
  for (const auto *samples : {&ds.train, &ds.val}) {
    for (const auto &s : *samples) {
      for (int id : atom_ids_of(s)) {
        if (ds.test_atom_ids.count(id)) {
          r.errors.push_back("test-atom rule combo leaked into train/val: " + s.intent);
          r.ok = false;
          break;
        }
      }
    }
  }
  // seen_test / unseen_test_ii must be genuine test combos (>=1 test atom)
  for (const auto *samples : {&ds.seen_test, &ds.unseen_test_ii}) {
    for (const auto &s : *samples) {
      const auto ids = atom_ids_of(s);
      const bool has_test = std::any_of(ids.begin(), ids.end(),
                                        [&](int id) { return ds.test_atom_ids.count(id) != 0; });
      if (!has_test) {
        r.errors.push_back("seen_test/unseen_test_ii sample has no test atom: " + s.intent);
        r.ok = false;
      }
    }
  }
  // unseen_test_i must be a pure train combo (so it isolates the template effect)
  for (const auto &s : ds.unseen_test_i) {
    for (int id : atom_ids_of(s)) {
      if (ds.test_atom_ids.count(id)) {
        r.errors.push_back("unseen_test_i sample uses a test atom: " + s.intent);
        r.ok = false;
        break;
      }
    }
  }

  return r;
}

void print_report(std::ostream &os, const CheckReport &r) {
  os << "net_data_check: n_total=" << r.n_total << " max_line_len=" << r.max_line_len << "/"
     << kMaxLen << " errors=" << r.errors.size() << " -> " << (r.ok ? "OK" : "FAILED") << "\n";
  if (!r.max_line_sample.empty())
    os << "net_data_check: longest request=\"" << r.max_line_sample << "\"\n";
  for (const auto &e : r.errors) os << "net_data_check: ERROR: " << e << "\n";
}

void dump_dataset(const NetDataset &ds, const std::string &path) {
  std::ofstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path + " for writing");
  f << "split\tcategory\ttemplate_id\tcombo_id\tintent\tcommand\n";
  const std::vector<std::pair<const char *, const std::vector<Sample> *>> splits = {
      {"train", &ds.train},
      {"val", &ds.val},
      {"seen_test", &ds.seen_test},
      {"unseen_test_i", &ds.unseen_test_i},
      {"unseen_test_ii", &ds.unseen_test_ii},
  };
  for (const auto &[name, samples] : splits)
    for (const auto &s : *samples)
      f << name << "\t" << s.category << "\t" << s.template_id << "\t" << s.combo_id << "\t"
        << s.intent << "\t" << s.command << "\n";
}

}  // namespace net_task
