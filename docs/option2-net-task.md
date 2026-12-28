# Option 2: a network connectivity / routing / ACL task (`--task net`)

This implements Option 2 of the Team 21 next-step spec
(`team21-next-step-spec.md`, not committed to this repo): replace both the
input sentences *and* the output commands of the original "home router Wi-Fi"
toy task with a more practical "turn a conversational network request into
connectivity/routing/ACL commands" task, while keeping the same C++ tinygpt
model, training loop and parallelization hooks (`ops.cc`/`ops.h`,
`model.cc`/`model.h`, `optimizer.cc` are untouched — see the "hard
constraint" note at the bottom).

The original Wi-Fi task is preserved byte-for-byte behind `--task wifi`,
which is also the default, so existing benchmarks (`tools/`, `bench_job.sh`)
and `./check` keep working exactly as before.

## Build and run

```sh
make                 # builds build/<variant>/{tinygpt,check} for every variant, as before
./check               # unchanged: gradient check, decode_step vs forward, weights round-trip
./tinygpt                            # --task wifi (default): identical to the original task
./tinygpt --task net                 # Option 2: connectivity/routing/ACL
```

All existing `--task wifi` flags and behavior (dataset, vocabulary of 45
characters, `kMaxLen=256`, training/eval procedure) are unchanged; this was
verified by diffing a short training run of this branch against a build of
`origin/main` with identical flags and seed — every non-timing output line
(loss, next-char accuracy, exact-match rate, the three printed examples) is
byte-identical (only wall-clock timings differ, as expected).

## The net task

### Entities (fixed, name-based — no arbitrary IPs)

| Kind | Names |
|---|---|
| Hosts | `app`, `db`, `dns`, `guest`, `pc`, `web` |
| Gateways (route target only) | `gw`, `gw2` |
| Protocols | `tcp`, `udp` |
| Ports | `22`, `53`, `80`, `443`, `5432` |

**Team-decision default:** `udp` is only ever paired with port `53`; every
other port is `tcp`-only. The spec explicitly leaves the port/protocol
defaulting rule as a team decision (section 3.4); this keeps the atom space
large enough to be meaningful (495 distinct single commands) while keeping
line lengths well under `kMaxLen`.

### Output grammar

```
link <A> <B>;                         A, B hosts, unordered (rendered A<B alphabetically)
route <SRC> <DST> via <GW>;           SRC, DST hosts; GW a gateway
allow <SRC> <DST> [<PROTO> <PORT>];   proto+port always together or both omitted
deny  <SRC> <DST> [<PROTO> <PORT>];
commit;                               always last
```

A full target is 1–3 commands followed by `commit;`, e.g.
`allow web db tcp 5432; deny guest db; commit;`. Canonical order: `link` →
`route` → `allow` → `deny`, then alphabetically by (first entity, second
entity, proto, port), with an omitted proto/port sorting before a present
one. Duplicate commands collapse to one; a request is never generated if it
would require both `allow` and `deny` for the same (SRC, DST, PROTO, PORT).
The record format is unchanged: `[INTENT] <request> [CMD] <commands>\n`.

### Input categories

| Code | Meaning |
|---|---|
| T | Fixed template phrasing (one per command pattern), the comparison baseline |
| P | Paraphrase — same meaning, different words/word order |
| C | Colloquial — `pls`, `u`, `dont`, dropped articles/punctuation |
| N | 1–2 character-level typos (delete/duplicate/transpose a letter), **never** on entity names, protocols or port digits |
| M | 2–3 commands joined with `and`/commas/`;` into one request; sub-phrases may themselves carry P/C/N variation |

T/P/C/N always describe exactly one command; only M is multi-command. This
is a team-decision simplification of the spec (which allows any category to
carry 1–3 commands) that makes the "breakdown by command count" metric
directly track the M category.

Implementation: `net_task.cc` defines ~5 hand-written phrasing templates per
(command pattern × category) group and ~4 "joiner" templates for 2- and
3-command M requests. The **last template in every group is reserved as
"unseen"** (a fixed, non-random partition — see below) so every pattern has
both seen and unseen phrasings available.

### Splits (Train / Val / Seen-Test / Unseen-Test)

Two independent axes, per spec section 3.8:

- **Rule combo** = the set of 1–3 concrete commands (entities included) in
  one request. Every fully-instantiated single command ("atom") is assigned
  to a **train-atom pool** (~80%) or a **test-atom pool** (~20%) by shuffling
  the full atom universe with a seed derived from `--seed`. A sample's combo
  is a *train combo* iff every atom in it is a train atom, and a *test
  combo* iff it contains at least one test atom.
- **Phrasing template**: every (pattern, category) template id and every
  joiner id is **seen** or **unseen** (the last one in its group, fixed at
  compile time, independent of `--seed` — see "team decisions" below).

This gives exactly the four quadrants from the spec, plus Val as a second
draw from the Train quadrant:

| Split | Rule combo | Template |
|---|---|---|
| Train | train | seen |
| Val | train | seen |
| Seen-Test | test | seen |
| Unseen-Test (i) | train | unseen |
| Unseen-Test (ii) | test | unseen |

Each sample stores its `category`, `template_id` (one id, or for M the
joiner id plus its constituent ids joined with `+`/`,`) and `combo_id` (its
atoms' ids, sorted). Samples are drawn with replacement from the applicable
pool (as the original wifi generator does from its 460/116 settings), with a
running cross-split dedup so the same request string is never reused in two
different splits (duplicates *within* a split are fine, same as wifi).

### Automated verification (`--task net --check-data`)

```sh
./tinygpt --task net --check-data \
  --train-samples 3000 --test-samples 800 --net-val-samples 600 \
  --net-unseen-test-i-samples 400 --net-unseen-test-ii-samples 400
```

Runs, over the whole generated dataset:

- **Leak checks**: no identical request string across splits; unseen
  templates never appear in Train/Val/Seen-Test (and vice versa); test rule
  combos never appear in Train/Val; Seen-Test/Unseen-Test(ii) are genuine
  test combos; Unseen-Test(i) is a genuine train combo; no request string
  maps to two different targets.
- **Grammar check**: every target obeys the grammar, is in canonical order,
  has no allow/deny contradiction, has 1–3 commands, and the request never
  contains the literal substring `[CMD]`.
- **Max line length report**: the longest generated line and whether it fits
  `kMaxLen`.

On the default sizes used above this prints `errors=0 -> OK` with
`max_line_len=232/256` (see `docs/` CI note below — re-run to get fresh
numbers for your chosen sizes, since larger datasets can occasionally hit a
longer worst-case line).

`--task net --dump-data FILE` writes every split to a TSV
(`split, category, template_id, combo_id, intent, command`) for manual
inspection, e.g. `awk -F'\t' '$1=="train"' FILE | less`.

### Vocabulary and length

- `--task net` uses `build_fixed_vocab()`: a fixed, data-independent
  vocabulary (padding, `\n`, then printable ASCII 32–126 — 96 symbols, 97
  with padding). It does not depend on the generated data at all, so it
  never silently changes when templates are edited.
- `Vocab::strict`: `encode()` now throws `std::runtime_error` on a character
  outside the vocabulary when `v.strict` is set (only `build_fixed_vocab()`
  sets it). `--task wifi` keeps `build_vocab()`'s original behavior
  (`strict=false`, unknown characters silently dropped) so its output is
  unchanged.
- `kMaxLen` stays `256` for both tasks — the net generator's templates were
  sized so the worst-case 3-command M request stays under that limit (empty
  margin is checked at generation time: `net_task.cc` throws if any
  generated line would exceed `kMaxLen`). This also means weight files
  remain incompatible across tasks only because of the vocabulary and shape
  check already in `model.cc`'s `save()`/`load()` (unchanged), not because of
  `kMaxLen`.

### Evaluation (`net_eval.cc`)

For every split, in addition to the existing teacher-forced loss and
next-character accuracy (unchanged, computed via `teacher_forced_eval`):

- **Exact match** — generated string equals the canonical target.
- **Command-set precision/recall/F1** — both generated and target text split
  on `;` (dropping `commit`), compared as sets (order-insensitive).
- **Grammar validity rate** — the generated text parses under the strict
  grammar (`net_task::parse_commands`): correct command syntax, known
  entities only, ends with `commit;`.
- Broken down by category (T/P/C/N/M) and by target command count (1/2/3),
  for every split including both Unseen-Test (i) and (ii).

`--dump-preds FILE` writes one TSV line per evaluated sample
(`split, category, cmd_count, intent, target, prediction, exact, f1,
grammar_ok`) across all splits, for error inspection.

## Team-decision items and the defaults chosen here

The spec marks many choices "팀 합의 필요" (team decision) or "제안"
(proposal, not a decision). Defaults chosen in this implementation:

| Item | Default chosen | Where |
|---|---|---|
| Command kinds | all four: link/route/allow/deny | `net_task.cc` |
| Port omitted meaning | all ports/protocols | grammar |
| Default protocol when only a port is given | `tcp`; `udp` only via explicit mention, and only ever for port 53 | templates |
| IP addresses | out of scope; name-based hosts only | entities |
| Subnets as entities | not added | entities |
| Max commands per request | 3 | `draw_sample` (`k = 2 + rng()%2` for M, else 1) |
| T/P/C/N command count | always exactly 1 (only M is multi-command) | category cycle |
| Data generation | in `data.cc`-adjacent code (`net_task.cc`), no external files | 3.7(1a) |
| Train/test rule-combo split ratio | ~80/20 of the atom universe | `make_net_dataset` |
| Seen/unseen template split | fixed (last template in each group), not seed-dependent | `add_group`/joiner tables |
| Split sizes | `--train-samples`/`--test-samples` reused for Train/Seen-Test; new `--net-val-samples`, `--net-unseen-test-i-samples`, `--net-unseen-test-ii-samples` | `config.h` |
| `kMaxLen` | kept at 256 (net templates sized to fit) | `data.h` unchanged |
| Model size / training steps | kept at the wifi defaults | `config.h` unchanged |
| Repeated-seed robustness runs | not automated here (left as a follow-up) | — |

Also still open, per spec section 6.3 ("미확인"): the Miyabi SIMD
disassembly check (5.1) and the final-report format/deadline are unrelated to
this code change and are not addressed here.

## Hard constraint: no parallelization/SIMD code was touched

Per the course AI-use policy, this change does not add, modify or reformat
any `#pragma omp`, `PAR_LINEAR`/`PAR_ATTN`/`PAR_OTHER`, or SIMD/vectorization
code. `ops.cc`, `ops.h`, `model.cc`, `model.h` and `optimizer.cc`/`.h` are
byte-identical to `origin/main` (`git diff origin/main --stat -- tinygpt/ops.cc
tinygpt/ops.h tinygpt/model.cc tinygpt/model.h` is empty). `check.cc` is also
unchanged and still runs the same three checks for every build variant.
