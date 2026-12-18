# DOTFSupport（Swift Package）

本倉是 `vChewing-LibVanguard` 的一部分，獨立出來是為了承載 DOTF 重排器所需的訓練工具集與模型素材。
套件內容為 `vChewing-LibVanguard` 內 `DOTFSupport` target 的對位實作，提供 vChewing 衛星應用所需的純評分重排器：
以 stdio MCP（JSON-RPC 2.0）接收候選字路徑，回傳每個候選的模型分數；加權融合、margin 與 tau 的判斷由宿主負責。

與 `vChewing-LibVanguard` 的 `DOTFSupport` 同步時，唯一刻意的實作差異是本倉沿用獨立的 CRC32 實作，不依賴 `SwiftExtension`。

## 版本支援

只支援兩種 Toolchain：

- **Swift 5.10.0**：使用 `Package@swift-5.10.swift`（static library、無平台限制、無測試目標）。
- **Swift 6.4 以上**：使用 `Package.swift`（dynamic library、macOS 12+、含測試）。

`Package@swift-6.0.swift`～`Package@swift-6.3.swift` 是封堵檔，於 manifest 載入時直接 `#error` 提示。
此配置與 `vChewing-LibVanguard` 的版本策略一致。

## 建置與測試

```bash
swift build -c release
swift test
```

執行（預設讀 `DOTF_MANIFEST` 或目前目錄的 `manifest.json`）：

```bash
DOTF_MANIFEST=manifest.json swift run reranker
```

亦可直接執行建置出的 `reranker` 二進位。

## 訓練與測試素材

先前的 Go 實作已移除；倉庫保留 Python 訓練腳本與資料生成工具：

- `train/train_dotf.py`、`train/dotf_numpy.py`：DOTF0001 模型訓練與 NumPy forward/backward 參考實作。
- `Sources/DOTFTrainer/`：macOS 專用的 `dotf-trainer` 產品，以 Accelerate（`cblas_sgemm`、vDSP、vForce）實作同一套 DOTF0001 訓練流程。Swift Package 以 `#if os(macOS)` 條件式加入此 target；其他平台不包含。CLI 參數與 `train/train_dotf.py` 對應，並提供 `--grad-check` 有限差分梯度檢查與 `--length-bucketed` 長度分桶批次（依 chunk 長度排序分組，降低 padding、每 epoch 每 chunk 恰跑一次）；權重初始化使用自帶的 SplitMix64 PRNG，因此產生的模型與 Python 版並非逐位元相同。
- `RawTexts/`：訓練語料（權利屬各作者所有）。
- `model/dotf.bin`、`manifest.json`：範例模型與 manifest。
- `Tools/gen_sjtl_testdata.py`：產生 `Sources/DOTFSupportMaterials4Tests/Resources/sjtl/` 的合成 SJTL 測試素材。
- `Tools/gen_pksm_testdata.py`：以同一組 INMU 例句產生 `Resources/pksm/` 的合成 PKSM0001／PKSM0002 測試素材與 golden。

```bash
make train            # 以內附範例語料重訓 DOTF0001 模型；只更新 manifest 的 model 與 model_crc32
make trainAccelerate  # 同上，改用 macOS Accelerate 版 dotf-trainer
make fixtures         # 重生合成 SJTL 與 PKSM 測試素材
```

直接執行 Accelerate 訓練工具：

```bash
swift run -c release dotf-trainer \
  --corpus RawTexts/GenshinChronicle/sample-article-about-genshin-teyvat-story.txt \
  --out-dir . --epochs 1500
```

可用參數與 Python 版相同（`--model-rel`、`--batch-size`、`--dim`、`--layers`、`--heads`、`--ffn`、`--ctx`、`--min-freq`、`--max-chars`、`--lr`、`--seed`、`--log-every`）；另可用 `--grad-check` 在訓練前檢查梯度，或加 `--length-bucketed` 啟用長度分桶批次以減少短 chunk 被長 chunk padding 浪費的算力。

內附範例模型以 `--min-freq 1 --epochs 1500 --lr 3e-3` 訓練，避免低頻字落入 UNK 而扭曲候選分數；`make train` 沿用相同預設。

`train/train_dotf.py` 只訓練模型並更新既有 `manifest.json` 的 `model` 與 `model_crc32`；不會生成或改寫宿主政策欄位（如 `weight`、`margin`、`tau`、`max_candidates`）。新模型需要 manifest 時，請以 `reranker --write-draft-manifest` 產生保守 draft，再由宿主端另行調校政策值；若訓練輸出目錄沒有既有的 `manifest.json`，訓練器會寫出模型並提示上述指令。

## MCP 契約（scores-only）

- Transport：stdin/stdout，一行一個 JSON-RPC 2.0 物件，UTF-8。
- 方法：`initialize`、`ping`、`tools/list`、`tools/call`（tool：`rerank`）。
- `tools/call` 的成功結果：

```json
{
  "generation": 7,
  "scores": [-0.85, -1.2]
}
```

`scores` 永遠與 `candidates` 等長、同序且為有限數值；舊的 `selected`／`order`／`confidence` 不再出現。
模型失敗、長度不符或非有限值時，回傳與候選等長的全 0 分數，讓宿主 fail-open 維持統計首選；單次請求的逾時由宿主控制（目前預設 2 秒）。
分數由模型以 log10 機率計算，再依 manifest 的 `score_base`（`log10`、`e`／`ln`、`log2`）換算。

## 支援的模型格式

### DOTF0001

本倉對應的原始模型格式：magic `DOTF0001`＋JSON header＋float32 tensors，char-level pre-LN causal transformer。
內附的範例模型在 `model/dotf.bin`，manifest 在 `manifest.json`。
詳細訓練腳本與資料在 `train/`、`RawTexts/`。

### SJTL0001–0006

善解輸入法（Bopomola）的 TinyLM 模型格式：支援 f32／int8、v1–v6 header、v6 boundary key 規則。
可用本套件讀取例如 `tinylm.sjtl`；manifest 的 `model_crc32` 為模型檔的 IEEE CRC32。

### Lingxi select package（`model.onnx`）

靈犀注音「0c-sequence-d512」select package：需要 `model.onnx` 與同目錄的 `manifest.json`、`vocab.json`。
模型需要 `readingChain`（Bopomola 注音字串，尾端聲調）。單音節會走 text mode（需非空 context），一般模式需 2–32 個音節。
套件內模型／詞彙會驗證 SHA-256 與 dictionary hash。

### PKSM0001–0002（Project Key）

Project Key 的字元級 GPT-2 整句模型（`sentence.bin`）：PKSM0001 為 FP16、PKSM0002 為 per-row 對稱 INT8，可選 self-normalized 旗標。
分數為整句（含句尾 `[SEP]`）的 log10 機率；**不讀 `readingChain`**。上下文依 Project Key 宿主規則處理：最近 62 個漢字、略過軟標點、其他非漢字折成 `[SEP][CLS]` 邊界，並依最長候選截 prefix。
模型檔為使用者自備的資料（Project Key 發行版所附權重為 CC-BY-SA-4.0）；本倉只含自製合成 fixture，不含真模型或第三方程式碼。

## 產生 draft manifest

```bash
reranker --write-draft-manifest <model-file-or-package-dir> [--output <path>]
```

支援 DOTF0001、SJTL0001–0006、PKSM0001／PKSM0002 檔案、Lingxi select 目錄或其 `model.onnx`。
未指定 `--output` 時輸出到 stdout。PKSM 的 draft 以模型 header 的 context 推導 `context_runes` 與 `max_syllables`；policy 數值（weight／margin／tau）仍需另行校準。

## 目錄

- `Sources/DOTFSupport/`：模型讀取、MCP server、manifest 與 draft manifest 實作。
- `Sources/DOTFSupportMaterials4Tests/`：測試用模型與合成 SJTL／PKSM 素材。
- `Sources/reranker/`：CLI 入口。
- `Tests/DOTFSupportTests/`：Swift 測試。
- `train/`、`RawTexts/`、`model/`、`manifest.json`、`Tools/`：訓練與資料生成相關內容。

## 授權

LGPL-3.0-or-later，見 `COPYING`、`LICENSES/preferred/LGPL-3.0-or-later` 與 `LICENSES/exceptions/CUSTOM_LGPLv3_EXCEPTION.md`。
