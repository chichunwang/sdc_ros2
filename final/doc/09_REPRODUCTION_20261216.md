# 30e 與 T2-23 重現紀錄（2026-12-16）

本文整理從乾淨的 `final/` Docker 環境重建 Track01 30e 與 Track02 T2-23 所需的版本、權重、快取步驟與歷史基準。這些命令重建的是歷史候選。歷史完整序列快取只用來對照舊結果，不保證符合官方逐幀存取規則。

## 歷史基準

| 候選 | 原 run | Git commit | variant | 幀數與結果 | 原提交 SHA256 |
| --- | --- | --- | --- | --- | --- |
| Track01 30e | [track01_full_2612161120](../outputs/run/track01_full_2612161120/test_info.json) | `d8079246d68e76afd8832efe7841b66e44fbdf35` | `t1_30e` | Test 799 幀，Dev HOTA 56.988，Public 61.521（使用者回報） | `cbd6131f7fc75d8febc6d9866940ff21933ecad5cd0781c3c73d1f79c666bc01` |
| Track02 T2-23 | [track02_full_2612151347](../outputs/run/track02_full_2612151347/test_info.json) | `d8079246d68e76afd8832efe7841b66e44fbdf35` | `rider_mode=require+rider_min_ratio=0.5+unmatched_iou=0.5+act_max_range=55+ego_radial_kappa=0.1+tent_same_class=1+max_out_range_car=45+act_max_range_car=45+seg=m2f_cs+scooter_road_min=0.5+flow=raft_l_truck08+flow_mode=confirm+rider_release=0.8+same_class=1+flow_rho_k=3+lift.ground_sig_own=1+lift.ground_sig_own_cls=Car,Scooter+flow_min_n=3+rider_window=10+flow_rho_signed=2+reacq_gap=5+reacq_iou_dist=8+truck=0.8` | Test 864 幀、2,715 筆，Dev HOTA 59.269，Public 72.179（使用者回報） | `a36bb824c78f7db5d11183457199e65038de527fd72d990930465bf96bf90627` |

兩個 run 的 `test_info.json` 含完整參數、資料與快取輸入 SHA256。`source_manifest.json` 記錄程式快照雜湊。雖然 run 都記錄相同 Git commit，當時工作樹含未提交修改及未追蹤檔案，因此該 commit 單獨不足以還原 run。需使用各 run 的 `source/`、`source_manifest.json` 與 `uncommitted.patch` 對照原始程式狀態。

30e 的 `pro_tag` 記為 `depthpro`，但 `pro_classes` 為空，不使用 Depth Pro 快取。實際深度快取為 `moge2`。T2-23 使用 `dav2L_518`，並以 `raft_l_truck08` 光流快取補進 truck 框。

## Docker 與資料

以專案提供的 Docker 建環境。Dockerfile 使用 `nvidia/cuda:12.8.1-devel-ubuntu22.04`、Python 3.10、PyTorch 2.7.1 與 torchvision 0.22.1 的 cu128 wheel。`requirements.txt` 固定 Ultralytics 8.3.40、Transformers 4.46.3、huggingface-hub 0.26.5、OpenCV 4.10.0.84 及其餘 Python 套件。GPU 推論需要可用的 NVIDIA GPU 與 Docker GPU 支援。

在專案 `final/` 目錄執行：

```bash
sg docker -c "scripts/dev.sh build"
sg docker -c "scripts/dev.sh up"
sg docker -c "scripts/dev.sh gpu"
```

資料包需依 [工作區資料架構](../AGENTS.md) 放到 `final/data/_download/`、`final/data/track01/` 與 `final/data/track02/`。資料只供課程用途，不要放入 Git 或送往外部服務。容器掛載專案為唯讀，只有 `final/outputs/` 可寫，模型與快取會留在 `outputs/cache/`。

## 模型來源與版本

| 用途 | 固定版本與來源 | 授權與待核對事項 |
| --- | --- | --- |
| 兩軌 2D 偵測 | Ultralytics 8.3.40，`yolo11x.pt`，assets v8.3.0，SHA256 `7bc158aa95c0ebfdd87f70f01653c1131b93e92522dbe15c228bcd742e773a24`。輸入 1440 px、conf 0.05、IoU 0.6。30e 用 TTA 標籤 `yolo11x_1440_tta`，T2-23 用 `yolo11x_1440`。[YOLO11 模型頁](https://docs.ultralytics.com/models/yolo11) · [weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt) | Ultralytics 將 YOLO11 列為 AGPL-3.0／Enterprise。使用前按交付情境核對適用條款。 |
| 30e 單眼公尺深度 | Hugging Face `microsoft/moge-2-vitl`，revision `5d29d9b5bfe84bf9bb6426e0222894818865d5a8`，`model.pt` SHA256 `3eefd4abb2102f38f12b2d1992e5ff15e4923e5431c67dd494afe157e0111cd5`。程式碼 `microsoft/MoGe` commit `085eb036a49278290eb3d00e8d0d7b53b0fce8dc`，相依 `utils3d-moge` commit `62f09d58509485564e24d5d9f6aac9ee9ebc0c37`。[權重與模型卡](https://huggingface.co/microsoft/moge-2-vitl/tree/5d29d9b5bfe84bf9bb6426e0222894818865d5a8) · [原始碼](https://github.com/microsoft/MoGe/tree/085eb036a49278290eb3d00e8d0d7b53b0fce8dc) | MoGe 程式碼 MIT，DINOv2 模組 Apache-2.0。權重 CC BY-NC-SA 4.0，並有上游資料集條款。依模型卡需遵守非商業、署名與相同方式分享條件。 |
| Track02 單眼深度 | Hugging Face `depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf`，revision `4eab4cf1983c2801c515804005214de56a4b67cc`，`model.safetensors` SHA256 `15f7de4b22f1b1194847ea694ee9ed6395563ba5cd52b70b87901f183c232c9a`。Transformers 4.46.3。[固定 revision](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf/tree/4eab4cf1983c2801c515804005214de56a4b67cc) | 現行固定 revision 的 Hugging Face 頁面標示 Apache-2.0。專案既有 [04 記錄](04_PIPELINE_AND_EXPERIMENTS_20261210.md) 寫 CC-BY-NC-4.0，兩者矛盾，報告或散布前應核對該 revision 的權重與上游訓練資料條款。 |
| 兩軌語意分割 | Hugging Face `facebook/mask2former-swin-large-cityscapes-semantic`，revision `062c2c0cf95dd6080a50b56ffc1fe2ad2d63513e`，`model.safetensors` SHA256 `60cfeba7f6e0294d8af9b89418b47225694201a783d0aca7b9d41e69f59180fd`。Transformers 4.46.3，bf16。[固定 revision 與 model card](https://huggingface.co/facebook/mask2former-swin-large-cityscapes-semantic/tree/062c2c0cf95dd6080a50b56ffc1fe2ad2d63513e) | Hugging Face 標示 `other`，model card 沒有說明權重授權全文。Mask2Former 原始程式碼 MIT 不代表權重也採 MIT。權重條款仍待確認。 |
| T2-23 光流 | torchvision 0.22.1 `raft_large`，`Raft_Large_Weights.C_T_SKHT_V2`，權重 SHA256 `ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322`。[torchvision 0.22 權重說明](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.optical_flow.raft_large.html) · [weights](https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth) | torchvision 程式碼 BSD-3-Clause。權重資料來自 FlyingChairs、FlyingThings3D、Sintel、KITTI Flow、HD1K 等資料集。權重及上游資料的再散布條款須與程式碼授權分開核對。 |

上述 SHA 與模型識別來自 [04 模型清單](04_PIPELINE_AND_EXPERIMENTS_20261210.md)、run 的 `test_info.json` 及快取 metadata。`scripts/cache_depth.py` 與 `scripts/cache_depth_new.py` 呼叫 `from_pretrained` 時沒有把表列的 Hugging Face revision 傳入，兩支程式也沒有核對模型權重 SHA。若模型倉庫 `main` 已變動，下面的原始命令可能下載不同版本。重現前需先確認實際下載版本及權重 SHA，否則不能視為精確重建。

## 建立 30e 快取與執行

MoGe-2 原始碼與相依套件放在 `outputs/cache/`，不修改 Docker 映像或專案 `requirements.txt`。以下 git 與 pip 命令都在 `final/` 目錄執行，pip 由 Docker 容器執行：

```bash
mkdir -p outputs/cache/src outputs/cache/pylib/depthnew
git clone https://github.com/microsoft/MoGe.git outputs/cache/src/moge_repo
git -C outputs/cache/src/moge_repo checkout 085eb036a49278290eb3d00e8d0d7b53b0fce8dc
sg docker -c "scripts/dev.sh exec pip install --no-deps --target outputs/cache/pylib/depthnew git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
```

接著依序生成偵測、MoGe-2 深度與 Mask2Former 快取。TTA 只在單張影像上作增強。快取器會略過已存在的輸出，因此乾淨重建時先確認 `outputs/cache/` 沒有舊的同名快取。

```bash
sg docker -c "scripts/dev.sh exec python scripts/cache_detections.py --weights yolo11x.pt --imgsz 1440 --conf 0.05 --tag yolo11x_1440_tta"
sg docker -c "scripts/dev.sh exec env PYTHONPATH=outputs/cache/src/moge_repo:outputs/cache/pylib/depthnew python scripts/cache_depth_new.py --model moge2 --seqs M02 S01 S02"
sg docker -c "scripts/dev.sh exec python scripts/cache_seg.py --seqs M02 S01 S02"
```

建立新 run，不覆寫原 run：

```bash
sg docker -c "scripts/dev.sh exec python scripts/run_track.py --track 01 --kind full --variant t1_30e"
```

## 建立 T2-23 快取與執行

依序生成非 TTA 偵測、Depth Anything V2 深度、Mask2Former 分割與 RAFT 基底快取。T2-23 的 `raft_l_truck08` 必須以前一個 `raft_l` 快取為基底。第二次光流執行只補 truck 框，既有框與特徵從基底複製。8 GB GPU 可在光流命令前設定 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 以控制記憶體碎片。

```bash
sg docker -c "scripts/dev.sh exec python scripts/cache_detections.py --weights yolo11x.pt --imgsz 1440 --conf 0.05 --tag yolo11x_1440"
sg docker -c "scripts/dev.sh exec python scripts/cache_depth.py --model depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf --short-side 518 --seqs M01 M02 M03 M04 --tag dav2L_518"
sg docker -c "scripts/dev.sh exec python scripts/cache_seg.py --seqs M01 M02 M03 M04"
sg docker -c "scripts/dev.sh exec env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/cache_flow.py --seqs M01,M02,M03,M04 --tag raft_l --det-tag yolo11x_1440 --depth-tag dav2L_518"
sg docker -c "scripts/dev.sh exec env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/cache_flow.py --seqs M01,M02,M03,M04 --tag raft_l_truck08 --det-tag yolo11x_1440 --depth-tag dav2L_518 --truck 0.8 --base raft_l"
```

以 run 紀錄裡的完整 variant 重建 T2-23：

```bash
sg docker -c "scripts/dev.sh exec python scripts/run_track.py --track 02 --kind full --variant 'rider_mode=require+rider_min_ratio=0.5+unmatched_iou=0.5+act_max_range=55+ego_radial_kappa=0.1+tent_same_class=1+max_out_range_car=45+act_max_range_car=45+seg=m2f_cs+scooter_road_min=0.5+flow=raft_l_truck08+flow_mode=confirm+rider_release=0.8+same_class=1+flow_rho_k=3+lift.ground_sig_own=1+lift.ground_sig_own_cls=Car,Scooter+flow_min_n=3+rider_window=10+flow_rho_signed=2+reacq_gap=5+reacq_iou_dist=8+truck=0.8'"
```

重建後先核對新 run `test_info.json` 的完整 `variant`、`input_sha256`、`dev_hota`、`test_stats` 與 `submission_sha256`。RAFT 與 PnP 在 GPU 上不保證逐位元一致，`cache_flow.py` 的註解也記錄此限制。若輸出 SHA 不同，先對照使用的模型 revision、權重 SHA、資料 SHA 及各快取 SHA，再記錄差異幅度與原因。歷史 Public 分數是使用者回報值，不是本文件重新提交所得。

## 合規限制與待補項目

官方規則要求目前幀輸出定案後，才能存取下一幀。30e、T2-23 的歷史流程會先載入整段序列的 pose 與快取，再進入逐幀 tracker。偵測、深度與語意快取雖以逐張影像產生，T2-23 的光流快取也只使用當前影像和前一張不同影像，整段快取預先存在並被載入，仍不能證明端到端流程符合逐幀存取要求。現有證據未顯示回填舊 ID，但這不消除預讀疑點。**歷史整包快取僅供結果比對與診斷，不保證官方合規，也不應描述成正式逐幀重現。**

逐幀正式入口與其命令待程式入口確定後補入本文。此處不預設函式、命令或合規測試方法。

仍需處理的重現缺口如下：

- 30e、T2-23 所需的 run source snapshot、未提交差異、未追蹤程式、資料與 `outputs/cache/` 都不隨乾淨 Git clone 一併提供。僅 checkout `d8079246d68e76afd8832efe7841b66e44fbdf35` 不足以得到歷史程式狀態。
- MoGe-2 與 Depth Anything V2 的快取腳本沒有鎖定模型 revision 或檢查下載權重 SHA。Mask2Former 有固定 revision，仍須核對該 revision 的權重雜湊。
- Mask2Former 權重授權標籤為 `other`，尚無可確認課程用途與再散布的完整條款。Depth Anything V2 的官方 model card 與專案既有授權紀錄不一致。MoGe-2 權重另受 CC BY-NC-SA 與上游資料集條款限制。RAFT 權重來源使用公開 torchvision 下載位置，但不能只以 torchvision 程式碼 BSD-3-Clause 推定所有權重與訓練資料均可再散布。
- `cache_flow.py` 會把歷史基底框複製到 `raft_l_truck08`，新增框的 GPU 推論與 PnP 不保證逐位元重現。原 run 的每個輸入快取 SHA 以對應 `test_info.json` 為準。
- `test_info.json` 中 `seed` 為 null。逐幀流程、模型 revision 與權重 SHA 完成固定前，不能承諾乾淨環境必定重建相同提交 SHA。

相關命令來源為 [30e 原 run](../outputs/run/track01_full_2612161120/source/scripts)、[T2-23 原 run](../outputs/run/track02_full_2612151347/source/scripts)、[快取腳本](../scripts/cache_detections.py)、[深度快取腳本](../scripts/cache_depth_new.py)、[分割快取腳本](../scripts/cache_seg.py)、[光流快取腳本](../scripts/cache_flow.py) 及 [T2-23 工作日誌](08_WORKLOG.md)。
