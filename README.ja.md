# GPUBLAST-CUDAの使い方

[English](README.md) · [配布ページ](https://github.com/light-suzuki/gpublast-cuda/releases) · [MITライセンス](LICENSE)

NVIDIAのGPUで、塩基配列やタンパク質配列の局所的な一致を調べます。入力にはFASTAとgzip圧縮したFASTAを使えます。BLAST+やminimap2を別にインストールする必要はありません。

検索先をGPU、BLAST+、minimap2から自動で選ぶ場合は、[SeqRoute](https://github.com/light-suzuki/seqroute)を使ってください。GPUBLAST-CUDAは独自の計算方法を使うため、BLAST+とはヒットの範囲や順位、E値が異なることがあります。NCBIのE値やBLAST+の全ヒットが必要なときは、BLAST+で条件を指定して検索してください。

## 最初にDNAを検索する

配布版はWindows用、Linux用ともにPTXを収録しています。`doctor --json` で `"embedded_ptx": true` と表示されることを確認できます。対応するNVIDIAのGPUとドライバーがあれば、実行時にNVRTCを別途インストールする必要はありません。

以下はWindowsのPowerShellで、実行ファイルと入力ファイルを置いたフォルダーから検索する例です。LinuxやWSL2 Ubuntuでは、冒頭の `.\gpublast-cuda.exe` を `./gpublast-cuda` に置き換えます。

```powershell
.\gpublast-cuda.exe doctor --json
.\gpublast-cuda.exe db build -i genome.fa -o genome.db
.\gpublast-cuda.exe doctor -d genome.db --bench
.\gpublast-cuda.exe blastn -d genome.db -q queries.fa -o hits.tsv --stats run.json
```

1. `doctor` でGPU名とVRAMの総容量、空き容量を調べます。`nvidia-smi` から取得できる場合は、PCIeの世代とレーン数も表示します。
2. `db build` が参照ゲノムを読み、検索用のデータベースを作ります。
3. `doctor -d` で、このデータベースを使うときの固定バッファーの容量を見積もります。実行時にはクエリやCUDA自体のためのVRAMも必要です。`--bench` は、メインメモリからGPUへの転送速度を測ります。ファイルの読み出し時間は含みません。
4. `blastn` が検索結果を `hits.tsv` に、処理時間と件数を `run.json` に保存します。出力先には新しい名前を指定してください。`-o` を省くと結果が標準出力に流れます。

## 検索の種類

|コマンド|問い合わせる配列|検索対象|
|---|---|---|
|`blastn`|DNA|塩基配列DB。11塩基の一致から探します|
|`megablast`|よく似たDNA|塩基配列DB。28塩基の一致から探します|
|`blastn-short`|短いDNA|塩基配列DB。7塩基の一致から探します|
|`blastp`|タンパク質|タンパク質FASTAまたはタンパク質DB|
|`blastx`|DNAを6通りの読み枠で翻訳|タンパク質FASTAまたはタンパク質DB|
|`tblastn`|タンパク質|DNAのFASTAまたは翻訳済みDB|
|`tblastx`|DNAを6通りの読み枠で翻訳|DNAのFASTAまたは翻訳済みDB|

塩基配列DBはフォルダー、タンパク質DBと翻訳済みDBはそれぞれ一つのファイルです。後ろの4コマンドでは、検索対象のFASTAを直接指定することもできます。

```powershell
.\gpublast-cuda.exe db build --type protein -i proteins.faa -o proteins.db
.\gpublast-cuda.exe db build --type translated -i regions.fa -o translated.db
.\gpublast-cuda.exe db verify -d proteins.db
.\gpublast-cuda.exe blastp -d proteins.db -q peptides.faa -N 5 --outfmt 6 -o proteins.tsv
.\gpublast-cuda.exe blastx -d proteins.faa -q transcripts.fa --outfmt json -o translated.json
.\gpublast-cuda.exe tblastn -d translated.db -q peptides.faa -o regions.tsv
.\gpublast-cuda.exe tblastx -d regions.fa -q transcripts.fa -o frame-pairs.tsv
```

## 結果の読み方

- FASTAでは、各見出しの最初の空白までを配列の識別子として使います。同じファイルの中で識別子が重ならないようにしてください。
- 標準のTSVには列名、配列上の開始位置と終了位置、読み枠、CIGAR、E値の常用対数などが入ります。位置は1から数え、両端を含みます。`--outfmt 6` は見出しを省いた12列、`--outfmt json` はJSON配列で出力します。
- `-N` はクエリ1本につき何本の対象配列まで結果を残すかを指定します。既定値は50です。`-N 0` でこの制限を外せます。`-e` は推定E値の上限、`--min-identity` と `--min-coverage` は一致率とクエリ被覆率の下限をパーセントで指定します。
- DNAの検索では、短い塩基配列の一致を探し、その左右を照合した上で、挿入や欠失を含む整列を計算します。3段階ともGPUで処理します。同じ配列どうしで位置の差が等しい起点は、1本の対角線につき1,048,576件まで扱えます。短い一致がない場合や、整列が計算範囲を外れた場合は、ヒットを見逃すことがあります。`--max-word-occurrences` で頻出する配列を除くと、検出感度が下がることがあります。
- `--stats` の `search.anchor_h2d_bytes` は、一致した箇所の左右を調べるためにGPUへ送ったデータの合計バイト数です。何回かに分けて転送した場合は、その合計が一度に使ったVRAMの容量を超えることがあります。
- タンパク質の検索にはSmith–Waterman法とBLOSUM62を使います。ギャップのコストは11にギャップの長さを加えた値です。複数の読み枠を調べた場合も、条件を満たした整列を対象配列ごとに最も得点の高いものから1件ずつ残します。各配列対で計算できるのは最大134,217,728セルです。`--fast` はアミノ酸3残基の一致で候補を絞るため、類似度の低い配列を見逃す場合があります。
- 入力の読み込み、翻訳、候補の整理、結果の並べ替え、一部の統計計算にはCPUも使います。GPUが使えない場合やVRAMが足りない場合、GPUで整列を計算できなかった場合は、CPU検索に切り替えずエラーで終了します。

## ソースからビルドする

64ビット環境でRust 1.88以降を使います。標準ビルドでは、実行時にNVIDIAドライバーとNVRTCの共有ライブラリを読み込みます。配布用にPTXを実行ファイルへ埋め込む場合は、NVRTCを利用できる状態で、ビルド前にPowerShellで `$env:GPUBLAST_EMBED_PTX = "1"` を実行します。PTXを埋め込むと実行時のNVRTCは不要です。どちらも検索にはCUDA対応のGPUとドライバーが必要です。

```powershell
cargo build --locked --release
cargo test --locked --all-targets
```

実機で7種類の検索と、GPUが見えない場合のエラー処理を検査するときは、次のテストを使います。

```powershell
cargo test --locked --test cuda all_seven_tasks_find_the_exact_target -- --ignored
cargo test --locked --test cuda hidden_device_never_writes_results -- --ignored
```

[GPUBLASTのコミットa40201f](https://github.com/light-suzuki/seqroute/commit/a40201fc939d1a60a497d3303a2285c55731bb80)からCUDAの検索機能を分離しました。元の[MITライセンス](LICENSE)を引き継いでいます。
