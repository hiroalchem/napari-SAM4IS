# napari-SAM4IS

[English](README.md) | [日本語](README.ja.md)

[![License Apache Software License 2.0](https://img.shields.io/pypi/l/napari-SAM4IS.svg?color=green)](https://github.com/hiroalchem/napari-SAM4IS/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/napari-SAM4IS.svg?color=green)](https://pypi.org/project/napari-SAM4IS)
[![Python Version](https://img.shields.io/pypi/pyversions/napari-SAM4IS.svg?color=green)](https://python.org)
[![tests](https://github.com/hiroalchem/napari-SAM4IS/workflows/tests/badge.svg)](https://github.com/hiroalchem/napari-SAM4IS/actions)
[![codecov](https://codecov.io/gh/hiroalchem/napari-SAM4IS/branch/main/graph/badge.svg)](https://codecov.io/gh/hiroalchem/napari-SAM4IS)
[![napari hub](https://img.shields.io/endpoint?url=https://api.napari-hub.org/shields/napari-SAM4IS)](https://napari-hub.org/plugins/napari-SAM4IS)


### Segment Anything Model (SAM) を用いたインスタンス・セマンティックセグメンテーションアノテーション用 napari プラグイン

これは Python 用の多次元画像ビューア [napari](https://napari.org/) のプラグインで、インスタンスセグメンテーションおよびセマンティックセグメンテーションのアノテーションを行えます。COCO 形式でのアノテーション出力にも対応しています。

----------------------------------

この [napari] プラグインは [Cookiecutter] を使い、[@napari] の [cookiecutter-napari-plugin] テンプレートから生成されました。

## インストール

**必要条件**: Python 3.10-3.13, napari 0.7.0 以降

> **1.2.0 以前からの更新について**: napari の必須バージョンが 0.7.0 に上がりました。0.6.x では、アノテーションの頂点をドラッグまたは追加したときに `IndexError: index N is out of bounds for axis 0 with size N` が発生し、描画が壊れることがありました。pip が依存関係の解決に失敗する場合は、先に napari を更新してください。napari のバンドル版アプリをお使いの場合は、新しい版をインストールしてください。

### Step 1: napari-SAM4IS のインストール

[pip] でインストールできます:

```bash
pip install napari-SAM4IS
```

conda でのインストール:

```bash
conda install -c conda-forge napari-SAM4IS
```

最新の開発版をインストールする場合:

```bash
pip install git+https://github.com/hiroalchem/napari-SAM4IS.git
```

### Step 2: Segment Anything Model のインストール（オプション - ローカルモデル使用時のみ）

**注意**: SAM モデルのインストールは、ローカルモデルを使用する場合にのみ必要です。API モードを使用する場合はこのステップをスキップできます。

#### SAM 1 (vit_h / vit_l / vit_b)

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
```

詳しい手順は [SAM インストールガイド](https://github.com/facebookresearch/segment-anything#installation) を参照してください。

#### SAM 3

SAM 3 は macOS 互換パッチ適用済みフォークが必要です:

```bash
pip install git+https://github.com/hiroalchem/sam3.git@patched-macos
```

[uv](https://docs.astral.sh/uv/) を使用する場合、sam3 とその依存パッケージが自動的に解決されます:

```bash
uv sync --group sam3
```

pip の場合は以下の依存パッケージも手動でインストールしてください:

```bash
pip install "numpy>=1.26" "timm>=1.0.17" "einops>=0.8,<0.9" "huggingface-hub>=0.30,<1" "av>=12" "pycocotools>=2"
```

> **重要**: SAM 3 を使用する前に、[SAM 3 Hugging Face リポジトリ](https://huggingface.co/facebook/sam3)でチェックポイントへのアクセスを申請してください。
>
> - **自動ダウンロード**: `huggingface-cli login` で認証後、チェックポイント欄を空のまま Load ボタンを押すと、重みが自動ダウンロードされます。
> - **手動ダウンロード**: HuggingFace リポジトリから `sam3.pt` をダウンロードし、プラグインのチェックポイント欄にローカルパスを指定してください。

## 使い方
### 準備
1. napari で画像を開き、プラグインを起動します（プラグイン起動後に画像を開くことも可能です）。
2. プラグインを起動すると、SAM-Box、SAM-Positive、SAM-Negative、SAM-Predict、Accepted の各レイヤーが自動的に作成されます。各レイヤーの使い方は後述します。
3. ローカルモデルまたは API モードを選択します:
   - **ローカルモデルモード (SAM 1)**: 使用するモデルを選択し、ロードボタンをクリックします（デフォルトのモデルが推奨です）。
   - **ローカルモデルモード (SAM 3)**: モデルドロップダウンから「SAM3」を選択します。モデル重みは HuggingFace から自動ダウンロードされます（ゲートアクセスが必要）。ローカルチェックポイントのパスを指定することも可能です。
   - **API モード**: 「Use API」チェックボックスをオンにし、API URL と API Key を入力します。モデルのロードは不要です。このモードは [LPIXEL Inc.](https://lpixel.net/) が [IMACEL](https://imacel.net/) を通じて提供する SAM API との連携を想定しています。API の利用に関するお問い合わせは [IMACEL](https://imacel.net/contact) へ直接ご連絡ください。
4. アノテーション対象の画像レイヤーを選択します。
5. インスタンスセグメンテーションとセマンティックセグメンテーションのどちらを行うかを選択します（現バージョンでは、3D 画像にはセマンティックセグメンテーションを選択してください）。
6. 出力レイヤーとして、インスタンスセグメンテーションの場合は「shapes」、セマンティックセグメンテーションの場合は「labels」を選択します（インスタンスセグメンテーションでは「Accepted」レイヤーも使用できます）。

### クラス管理
セグメンテーション結果に割り当てるアノテーションクラスを定義できます。クラスは階層構造（親子関係）をサポートしています。

1. **Class Management** セクションで、クラス名を入力して **Add**（または Enter キー）をクリックすると新しいトップレベルクラスが追加されます。
2. サブクラスを追加するには、ツリー内で親クラスを選択し、サブクラス名を入力して **Add Sub** をクリックします。
3. ツリー内のクラスをクリックして選択します。選択したクラスが以降のアノテーションに割り当てられます。
4. クラスを再割り当てするには、出力 Shapes レイヤーで既存のアノテーションを選択し、目的のクラスをクリックします。
5. サブクラスを持つクラスは削除できません。先にサブクラスをすべて削除してください。使用中のクラスも削除できません。
6. YAML ファイルからクラス定義を読み込めます（**Load** をクリック）。対応フォーマット:
   ```yaml
   # 新しい階層フォーマット
   classes:
     - id: 0
       name: 動物
       children:
         - id: 1
           name: 猫
         - id: 2
           name: 犬
     - id: 3
       name: 乗り物
   ```
   ```yaml
   # 旧フラットフォーマット（引き続きサポート）
   names:
     0: 猫
     1: 犬
     2: 鳥
   ```
7. クラス定義は COCO JSON 出力と同じディレクトリに `class.yaml` として自動保存されます。

### SAM によるアノテーション
1. SAM-Box レイヤーを選択し、矩形ツールでセグメンテーション対象のオブジェクトを囲みます。
2. 自動セグメンテーションマスクが生成され、SAM-Predict レイヤーに出力されます。
3. ポイントプロンプトを追加して予測を調整できます。SAM-Positive レイヤーをクリックして含めるべきポイントを追加し、SAM-Negative レイヤーをクリックして除外すべきポイントを追加します。
4. さらに調整が必要な場合は、SAM-Predict レイヤーで行います。
5. アノテーションを承認または拒否するには、キーボードで **A** または **R** を押します。
6. アノテーションを承認すると、セマンティックセグメンテーションの場合はラベル 1 として出力され、インスタンスセグメンテーションの場合はポリゴンに変換されて指定のレイヤーに出力されます。現在選択中のクラスがアノテーションに割り当てられます。
7. アノテーションを拒否すると、SAM-Predict レイヤーのセグメンテーションマスクは破棄されます。
8. 承認または拒否の後、SAM-Predict レイヤーは自動的にリセットされ、SAM-Box レイヤーに戻ります。

### SAM 3: 一括検出（Detect All）

SAM 3 使用時には、一括検出のための追加機能が利用できます:

1. **プロンプトモード**: SAM3 Prompt セクションのラジオボタンで、テキスト・ボックス・テキスト+ボックスの各プロンプトを選択できます。
2. **ボックスプロンプト**: SAM-Box レイヤーにバウンディングボックスを描画し、**Detect All** をクリックしてボックス内の全インスタンスを検出します。
3. **テキストプロンプト**: テキストプロンプトとしてクラス名や説明を入力します。テキストは現在選択中のクラス名から自動的に取得されます。
4. **エグゼンプラーベースの検出**: 出力 Shapes レイヤー（例: Accepted）で1つ以上のシェイプを選択し、**Detect All** をクリックします。選択したシェイプがエグゼンプラーのボックスプロンプトとして使用され、画像内の類似オブジェクトを検出できます。
   - エグゼンプラー選択を有効にするには、出力 Shapes レイヤーがアクティブレイヤーである必要があります。
   - 選択したエグゼンプラーシェイプはすべて同じクラスに属する必要があります。
   - エグゼンプラーボックスと SAM-Box の入力を組み合わせることも可能です。

   https://github.com/user-attachments/assets/daee138c-1185-428f-a787-71a53fffcee6

5. **IoU 重複フィルタリング**: アノテーションの重複を防ぐため、既存シェイプとの IoU が設定した閾値（デフォルト: 0.5）を超えるマスクは自動的にフィルタリングされます。
   - **IoU Threshold** スピンボックスで閾値を調整できます。
   - **Same class only** にチェックを入れると同一クラス内のみで重複フィルタリングを行い、チェックを外すと全クラス横断でフィルタリングします。
   - 重なりはマスク同士で計算されます。バウンディングボックスは「触れ得ないペアを除外する」用途にのみ使われるため、X 字に交差する 2 つの細長い物体（外接矩形はほぼ一致するが実際の重なりはごくわずか）も、正しく別々の検出として残ります。

### 手動アノテーション（SAM なし）
**Manual Mode** を有効にすると、SAM を使わずにアノテーションを行えます。

1. **Manual Mode** チェックボックスをオンにします。SAM 関連のコントロールとレイヤーが非表示になります。
2. SAM-Predict レイヤーがペイントモードに切り替わります。レイヤーコントロールパネルから napari 標準の Labels ツール（ペイントブラシ、消しゴム、塗りつぶし）を使ってアノテーションを描画します。
3. ブラシサイズは napari 標準の Labels コントロールで調整します。
4. SAM モードと同様に、**A** で承認、**R** で拒否します。
5. 承認後、ペイントされたマスクはポリゴンに変換（インスタンスモード）または出力 Labels レイヤーにマージ（セマンティックモード）され、選択したクラスが割り当てられます。

### 穴あき形状（ドーナツ型）
リング状の構造、核を除いた細胞、開口部越しに見える物体など、穴を持つアノテーションをインスタンスモードで作成できます。

SAM が穴を含むマスクを返した場合、Accept 時に穴はそのまま保持されます。追加の操作は不要です。

手で描く場合、napari のポリゴンツールでは穴を直接作れないため、リングを別々に描いてからマージします。

1. 外周を通常のポリゴンとして描きます。
2. 内周を 2 つ目のポリゴンとして、外周の内側に完全に収まるように描きます。
3. 両方を選択（shift+クリック）して **H** キー、または **Merge as Hole (H)** ボタンを押します。内側のリングが穴になった 1 つのアノテーションになります。
4. 後から編集する場合は、選択して **U** キー（**Split Rings**）でリングごとに分解し、編集してから再度マージします。

他の shape に完全に含まれる shape が穴になります。穴の内側に入れ子になった shape は、再び中身の詰まった島として扱われます。穴は napari の連結リング形式のまま単一ポリゴンとして COCO に書き出され、`area` も穴を除いた値になります。

**マージ済み shape の編集について**: 各リングは始点の頂点を繰り返して閉じているため、その頂点は配列上に 2 つ存在し、napari は両方をクリック可能な頂点として表示します。片方だけを動かしたり削除したりすると、見た目は正しいままリングとして分解できなくなります。編集は **U** → 編集 → **H**、または **E** で SAM-Predict に戻して描き直す手順を推奨します。壊れてしまった場合、**U** は描画結果からリングを復元するフォールバックを行います（座標はピクセル単位に丸められます）。

**下流ツールとの互換性**: `pycocotools` と OpenCV（`cv2.fillPoly`）はこの形式を正しくラスタライズします（リファレンスのドーナツマスクと照合して確認済み）。**Shapely は正しく扱えません**。`shapely.geometry.Polygon()` は自己交差として invalid 判定になり、一般的な修復手段である `buffer(0)` は穴を塗り潰してしまいます。Shapely を経由して COCO ポリゴンを読み込むパイプラインでは、リングを明示的に分解して `Polygon(shell, holes)` を構成してください。

### アノテーションの輪郭線を個別に非表示にする
アノテーションが重なって見づらいときなどに、選択したアノテーションの輪郭線だけを非表示にできます。

1. 出力 Shapes レイヤーで、隠したいアノテーションを選択します（shift+クリックで複数選択）。
2. **Alt+H** キー、または **Hide/Show Selected (Alt+H)** ボタンを押すと、輪郭線が非表示になります。
3. 非表示のアノテーションを選択してもう一度 **Alt+H** を押すと、再表示されます（選択の中に表示中のものが混ざっている場合は、まとめて非表示になります）。
4. **Alt+Shift+H** キー、または **Show All (Alt+Shift+H)** ボタンで、非表示にした輪郭線をすべて再表示します。ボタンには非表示中の数が表示されます。

非表示は見た目だけの変更です。アノテーションの形・クラス・属性は変わらず、非表示のままでも保存されます。非表示の状態そのものは保存されず、読み込み直すとすべて表示されます。また、**Display Settings** で **Accepted edge color** を変更すると、すべての輪郭線が再表示されます。

### アノテーション属性
各アノテーションに品質管理ワークフローを支援する追加属性を設定できます。

1. 出力 Shapes レイヤーで1つ以上のアノテーションを選択します。
2. **Annotation Attributes** パネルで以下を設定できます:
   - **Unclear boundary**: オブジェクトの境界が曖昧なアノテーションをマークします。
   - **Uncertain class**: オブジェクトのクラスが不確定なアノテーションをマークします。
3. **Accept Selected** をクリックすると、選択したアノテーションがレビュー済みとしてマークされます（ステータスが "approved" に設定され、タイムスタンプが記録されます）。**Accept All** をクリックすると、すべてのアノテーションを一括でレビュー済みにできます。
4. 属性は COCO JSON 出力の各アノテーションの `"attributes"` フィールドに保存されます。
5. 複数のアノテーションが選択され、属性値が異なる場合、チェックボックスは混合状態のインジケータを表示します。

### 表示設定（Display Settings）
**Display Settings** パネルでアノテーションレイヤーの外観をカスタマイズし、設定を次回起動時に引き継ぐことができます。

- **Accepted edge color**: カラースウォッチをクリックしてカラーピッカーを開き、承認済みアノテーションの輪郭色を変更します。変更は Accepted レイヤー上の既存シェイプに即座に反映され、次回起動時にも復元されます。
- **Annotation text color**: カラースウォッチをクリックして、アノテーションシェイプに表示されるクラスラベルのテキスト色を変更します。
- **Annotation text size**: スピンボックスでクラスラベルのフォントサイズを変更します。

設定は OS のユーザー設定ディレクトリ（macOS では `~/Library/Preferences/napari-SAM4IS/` など）内の `settings.json` に保存され、次回起動時に自動的に復元されます。

### アノテーションの保存と読み込み
1. labels レイヤーに出力した場合は、napari 標準の機能でマスクを保存できます。
2. shapes レイヤーに出力した場合は、napari 標準の機能で shapes レイヤーを保存するか、**Save** ボタンをクリックしてフォルダ内の各画像に対応する COCO 形式の JSON ファイルを出力できます（JSON ファイルは画像と同じ名前になります）。クラス定義も同じディレクトリに `class.yaml` として保存されます。
3. 以前保存したアノテーションを読み込むには、**Load** ボタンをクリックして COCO JSON ファイルを選択します。アノテーション、クラス定義、属性が復元されます。
4. 画像コンボボックスで画像を切り替えると、プラグインは以下の動作をします:
   - 未保存のアノテーションがある場合、保存を確認するダイアログを表示（Save / Discard / Cancel）
   - 出力レイヤーを自動的にクリア
   - 対応する JSON ファイルが存在する場合、アノテーションを自動読み込み



## コントリビュート

コントリビュートを歓迎します。テストは [tox] で実行できます。
プルリクエストを提出する前に、カバレッジが少なくとも同等以上であることを確認してください。

## ライセンス

[Apache Software License 2.0] ライセンスの下で配布されています。
「napari-SAM4IS」はフリーかつオープンソースのソフトウェアです。

## Citation

napari-SAM4IS を研究に使用した場合は、以下の形式で引用してください：

```bibtex
@software{kawai_napari_sam4is,
  author  = {Kawai, Hiroki},
  title   = {napari-SAM4IS},
  url     = {https://github.com/hiroalchem/napari-SAM4IS},
  license = {Apache-2.0},
}
```

## Issues

問題が発生した場合は、詳細な説明とともに [Issue を報告](https://github.com/hiroalchem/napari-SAM4IS/issues) してください。

[napari]: https://github.com/napari/napari
[Cookiecutter]: https://github.com/audreyr/cookiecutter
[@napari]: https://github.com/napari
[Apache Software License 2.0]: http://www.apache.org/licenses/LICENSE-2.0
[cookiecutter-napari-plugin]: https://github.com/napari/cookiecutter-napari-plugin

[tox]: https://tox.readthedocs.io/en/latest/
[pip]: https://pypi.org/project/pip/
[PyPI]: https://pypi.org/
