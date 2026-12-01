# TinyGPT — 直列ベースライン（C++17, 標準ライブラリのみ）

app.cc と同じ課題（ルータ設定の意図文 → コマンド文字列）を、予備実験で決めた
causal transformer で解く直列版。予備実験（PyTorch）はこのブランチには含めていない。OpenMP / CUDA で並列化する出発点として書いている。

## ビルドと実行

```bash
module purge && module load nvidia/25.9 cuda/12.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
make            # 全バリアント（下記）の tinygpt と check。./tinygpt, ./check は serial 版へのリンク
./check         # 勾配・生成経路・重みファイルの検査
./tinygpt       # 推奨設定で学習 → 評価（計算ノードで）
```

主なオプション（既定値 = 推奨設定）: `--steps 12000 --batch 8 --lr 0.3 --momentum 0.9 --warmup 100
--n-layer 2 --n-head 4 --d-model 64 --d-ff 256 --test-samples 600 --eval-exact-n 600 --seed 42`
（`--no-cosine` で cosine 減衰なし）。

重みファイル:

- `--save-weights FILE`: 学習後に重みを保存
- `--load-weights FILE`: 重みを読み込み、**学習をせずに**評価と生成（推論）だけを行う。
  モデルの形（`--d-model` など）と語彙（`--seed`, `--train-samples`）が保存時と違うとエラー

## 結果（Miyabi 計算ノード, Grace 1 コア, clang++ -O3）

| 項目 | 値 |
|---|---|
| 学習 | 12,000 steps（1,500 回の重み更新）で **254 s**、6,640 文字/s |
| teacher-forced 評価（600 件） | 7.7 s、次文字正解率 1.0000 |
| 生成（600 件, KV キャッシュ） | 7.6 s、**完全一致 600/600** |
| 全体 | 269 s |

（参考: app.cc のデフォルトは全体 204 s で完全一致 0/200）

## ファイル

| ファイル | 内容 |
|---|---|
| `config.h/.cc` | コマンドライン引数 |
| `data.h/.cc` | データ生成（app.cc と同一）、語彙、パディング付きミニバッチ `Batch` |
| `ops.h/.cc` | 演算カーネル: embedding, linear, LayerNorm, ReLU, causal attention, softmax+交差エントロピー（各 forward / backward） |
| `model.h/.cc` | パラメータ配置、forward / backward、生成用 `decode_step`（KV キャッシュ） |
| `optimizer.h/.cc` | 勾配ノルムのクリップ、モーメンタム SGD、学習率（warm-up + cosine） |
| `evaluate.h/.cc` | teacher-forced 評価、貪欲生成 |
| `main.cc` | 学習ループと評価の呼び出し、時間計測 |
| `prof.h/.cc` | 演算ごとの時間計測（`PROF_SCOPE`）。呼び出し側（`model.cc`, `main.cc`）に置いてある |
| `check.cc` | 検査: 有限差分との勾配比較、`decode_step` と `forward` の一致、`--dump` |
| `Makefile` | バリアント（段階）ごとに `build/<variant>/` へビルド |
| `run_job.sh` | 計算ノードで全バリアントをビルドし、`check` を複数スレッド数で実行 |
| `bench_job.sh` | 計測用ジョブ。ビルド済みバイナリをスレッド数 × 繰り返し回数だけ実行し、1 実行 1 ログで `results/` に保存 |
| `tools/submit_bench.sh` | バイナリを `snapshots/` にコピーしてから `bench_job.sh` を投入する |
| `tools/summarize_runs.py` | `results/*.log` を集計（中央値・最小・最大、演算別の内訳、ベースライン比の速度向上） |
| `tools/compare_with_torch.py` | `./check --dump f` の重み・勾配を PyTorch autograd（float64）と比較 |

## 時間の測り方

`./tinygpt` は学習と teacher-forced 評価のあとに、演算ごとの時間を出力する:

```
profile[train] section=linear_fwd_qkv group=linear phase=forward calls=3000 time_ms=... share=... gflops=...
profile[train] group=attention time_ms=... share=...
profile[train] phase=backward time_ms=... share=...
profile[train] unaccounted time_ms=... share=...
```

- `share` は学習時間（`training_time_ms`）に対する割合。`unaccounted` はどの区間にも入らない時間（ログ出力など）
- linear は層ごとの形が違うので `qkv / out / ff1 / ff2 / cls` に分けてある
- `gflops` は linear と attention のみ。パディング行も含め、ループが実際に計算した量で数える
  （linear: forward 2·N·in·out、backward 4·N·in·out。attention: forward 2·B·C·T(T+1)、backward 4·B·C·T(T+1)）
- 計測は ops.cc の外側にあるので、ops.cc を並列化しても同じ区間で比べられる。
  GPU カーネルのように非同期に動くものは、区間の終わりで同期してから測ること

## 実験の進め方（段階ごとの比較）

### バリアント

ソースは 1 つで、段階はプリプロセッサのスイッチで切り替える。`Makefile` の `VARIANTS` と `FLAGS_<name>`:

| バリアント | フラグ | 実行ファイル |
|---|---|---|
| `serial` | なし（`-fopenmp` も付けない = 元のコード） | `build/serial/tinygpt` |
| `linear` | `-fopenmp -DPAR_LINEAR` | `build/linear/tinygpt` |
| `linear_attn` | `-fopenmp -DPAR_LINEAR -DPAR_ATTN` | `build/linear_attn/tinygpt` |
| `all` | `-fopenmp -DPAR_LINEAR -DPAR_ATTN -DPAR_OTHER` | `build/all/tinygpt` |

並列化のコードは、その段階のマクロで囲んで書く（例: `linear_forward` の指示文を
`#ifdef PAR_LINEAR` … `#endif` で囲む）。こうすると serial はいつでも元のコードのままで、
前の段階も作り直せる。段階を増やすときは `VARIANTS` に名前を足し、`FLAGS_<name>` を定義する。
プログラムは最初に `build_variant=... openmp=... omp_max_threads=...` を出力する。

### 手順（Miyabi）

```bash
make                                  # ログインノードでビルド
qsub run_job.sh                       # 計算ノードで全バリアントの check（1, 4, 18 スレッド）

# 1 回だけ: serial で学習して重みを保存（約 5 分）
tools/submit_bench.sh serial 1 1 train -- --save-weights weights/default.bin

# 推論だけを計測（学習済みの重みを読み込む）
W="--load-weights weights/default.bin"
tools/submit_bench.sh serial 1 5 -- $W                         # 直列ベースライン 5 回
tools/submit_bench.sh linear "1 2 4 8 12 18" 5 -- $W           # スレッド数を振って 5 回ずつ
tools/submit_bench.sh linear_attn "1 2 4 8 12 18" 5 -- $W

python3 tools/summarize_runs.py results/*.log --csv summary.csv   # 集計
```

`tools/submit_bench.sh VARIANT "THREADS" REPS [LABEL] [-- プログラムのオプション]`:

- `build/VARIANT/tinygpt` がソースより古ければ止まる（先に `make`）
- バイナリを `snapshots/<label>_<日時>_<commit>` にコピーしてから投入する。投入後にソースを
  書き換えてビルドし直しても、待ち行列のジョブは投入時のバイナリで動く。
  未コミットの変更があれば、その差分も `.diff` として隣に保存する
- 1 ジョブの中で「繰り返し × スレッド数」を全部実行する（`OMP_PROC_BIND=close`, `OMP_PLACES=cores`）。
  ログは `results/<label>_t<threads>_r<rep>_<日時>_<job>.log`
- 1 ジョブの制限時間は 12 分。学習ありの実行（約 4.5 分）は 1 ジョブ 1〜2 回にする
- lecture-mig で使えるのは 18 コア（`nproc=18`）

`tools/summarize_runs.py` は、実行を（推論のみ / 学習あり）×ラベル×スレッド数でまとめ、
中央値・serial（1 スレッド）に対する速度向上・完全一致率と、teacher-forced 評価の演算グループ別の時間を表にする。
`--csv` はグラフ用（`mode,label,threads,runs,metric,median,min,max`）、`--detail` は min / max / ばらつき。

注意:

- 演算ごとの時間は、学習（`profile[train]`）、teacher-forced 評価（`profile[eval]`）、
  生成（`profile[gen]`）のそれぞれで出る。生成は 1 文字ごとに約 25 区間を測るので、計測自体で
  生成時間が 1〜4% ほど長くなる（ログインノードで計測。並列版も同じ計測が入るので比較は公平）。
  生成だけの区間: `kv_cache_store`（K, V をキャッシュへ書く）、`greedy_pick`（次の文字の argmax）
- 推論の時間が短くて測定がぶれるときは、`--test-samples 3000 --eval-exact-n 3000` のように件数を増やす
  （テスト用の文は学習に使わないので、同じ重みのまま増やせる）
- `prof` の計測（`PROF_SCOPE`）はスレッドセーフではない。`forward` の呼び出し自体を
  複数スレッドから同時に行う並列化（例: 生成を文ごとに並列化）をするなら、その区間では計測を外すか工夫が要る
- 生成（`decode_step`）は `Model` の作業用バッファ（`g_x_` など）を共有している。
  文ごとに並列化するなら、スレッドごとにバッファを持たせる必要がある

## 計算の流れ

1 回の重み更新（`main.cc` の `train`）:

1. 学習用 460 設定から 8 行を引いて `Batch` を作る（B=8, T=最長行 ≤ 256, N=B·T 行）
2. `Model::forward`: 下表の順に計算し、逆伝播に必要な中間値を保存
3. `Model::backward`: 逆順に勾配を計算（パラメータ勾配は `+=` で蓄積）
4. 勾配ノルムが 5 を超えたら縮小 → モーメンタム SGD で更新

| 段 | 関数 | 形 | 1 行あたり FLOP の目安 |
|---|---|---|---|
| 埋め込み | `embedding_forward` | (N, 64) | – |
| ×2 層: LN1 → QKV | `layernorm_forward`, `linear_forward` | (N,64)→(N,192) | 2·64·192 |
| 　 attention（4 ヘッド × 16 次元, 因果） | `attention_forward` | (B,4,T,T) | 4·64·(t+1) |
| 　 出力射影 + 残差 | `linear_forward`, `add` | (N,64) | 2·64·64 |
| 　 LN2 → FFN（64→256→64, ReLU）+ 残差 | | (N,256) | 2·2·64·256 |
| 最終 LN → 出力 | `linear_forward` | (N,45) | 2·64·45 |
| 損失 | `softmax_cross_entropy` | コマンド部分の位置だけ | – |

backward は forward の約 2 倍。学習時間の大半は linear（行列積）と attention。

パラメータは `ParamSet::data`（float 1 本, 121,773 要素）にまとめて置き、各テンソルはそこへの
ポインタ（`Weights`）。勾配 `grads` も同じ配置なので、勾配のゼロ化・ノルム・更新は 1 重ループ。
GPU へは 1 回の転送で済む。

## 並列化の手がかり

`ops.cc` の各ループに `PARALLEL:`（書き込みが衝突しない軸）と `REDUCTION:`（和をとるので
並列化に注意が要る箇所）を書いてある。主なもの:

| 箇所 | 並列軸 | 注意 |
|---|---|---|
| `linear_forward` | 行 n × 出力 o | 行列積そのもの |
| `linear_backward` の dx | 行 n | – |
| `linear_backward` の dW, db | 出力 o | n についての和（o で分ければ衝突しない） |
| `attention_forward` | バッチ b × ヘッド h × クエリ i | i ごとに仕事量が違う（因果マスクで i+1 個） |
| `attention_backward` | b × h、内側は 3 パスに分けてある | パス 1・2 はクエリ i、パス 3 はキー j で分割すれば衝突なし |
| `layernorm_*` | 行 n（dg, db は列 c） | 行内の和 |
| `embedding_backward` | 列 c | 同じ文字・同じ位置への加算が衝突する |
| `grad_norm` | 要素 i | 全体の和 |
| `MomentumSGD::step`, `scale_grad` | 要素 i | – |
| 評価・生成 | テスト行ごと | 生成は行ごとに KV キャッシュが要る |

重みの更新は毎回の更新が前の更新に依存するので逐次。並列化するのは 1 回の更新の中
（バッチ・位置・ヘッド・行列積）と、評価・生成。

## 正しさの確認

- `./check`:
  1. 勾配と中心差分の比較（float と ReLU の折れ目のため近似。90% 以上が 5% 以内なら OK）
  2. KV キャッシュを使う `decode_step` と、まとめて計算する `forward` の logits の一致
  3. 重みファイルの保存 → 読み込みで重みが変わらないこと
- 並列版は `build/<variant>/check` を複数のスレッド数で（`qsub run_job.sh`）
- `./check --dump f && python tools/compare_with_torch.py f`: PyTorch autograd との比較。
  現在の実装は全テンソルで相対誤差 < 1e-6。

並列化したら、まずこの 2 つと「学習ロスの推移・完全一致率が直列版とほぼ同じか」を確認する。
（並列化で和の順序が変わるので、ビット単位では一致しない。）
