@AGENTS.md

## Claude Code subagent（覆蓋上方 Codex 角色表）

主 agent 模型保持使用者選擇；以下工作主動委派，降低主對話文本量。最多同時 2 個，subagent 不再委派。

| 角色 | 模型 | 何時委派 |
| --- | --- | --- |
| `quick-scan` | haiku | 唯讀找檔、log 摘要、CSV／SHA 核對、讀大檔只取結論 |
| `docs-helper` | sonnet | 依確認事實整理文件、README、連結與命令 |
| `small-fix` | sonnet | 原因已確認的局部小修＋輕量檢查 |
| `run-analysis` | sonnet | full run 完成後產生 analysis/ 圖表與 manifest |
| `Explore`（內建） | haiku | 跨多目錄的廣泛搜尋 |

- 算法、CUDA／solver／數值、frame／時間／尺度契約、跨模組設計與最終驗證留在主 agent。
- 委派 prompt 交代：背景、讀寫範圍、驗收標準、禁止動作、要求精簡回報。主 agent 檢查 diff 與證據，不直接轉述。
- 一兩個指令能完成的事不委派。

## 工作日誌與壓縮（Claude Code 專用）

- Final 的進度與細節寫在 `final/doc/08_WORKLOG.md`（規則見 `final/AGENTS.md`「交接與工作日誌」）。對話會被壓縮，細節只留在對話裡就會遺失。
- **每次開工、以及發現對話已被壓縮（出現摘要）時**：先讀 08 的「目前狀態」與最新日誌，再繼續工作。
- **到一個段落就寫**，不等使用者要求或對話結束：full run 分析完、判斷採用與否、打包上傳檔、長時間 GPU 工作前、收到 Kaggle 分數後、連續工作約一小時。寫細節（run、設定、數字、腳本路徑、判斷、死路、下一步），並更新「目前狀態」。
- 記憶（`~/.claude/projects/.../memory/`）只放決策、教訓與使用者偏好，再指向 08；分數歷史與實驗細節不放記憶。
