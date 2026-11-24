# GIT_INITIALIZATION_REPORT

日期：2026-11-24。仅在本机工作区根目录 `C:\Users\23646\Desktop\各种改稿\ILiPar` 操作，没有连接 GitHub、配置 remote 或推送；没有修改原始算法、数据、图像或权重。

## 安装与仓库

| 检查 | 实际结果 |
|---|---|
| 安装前 | `Get-Command git`、`where.exe git` 无结果；`winget list --id Git.Git --exact --accept-source-agreements` 未列出安装项。 |
| 安装命令 | `winget install --id Git.Git -e --source winget`；winget 输出 Git.Git 2.56.1、Git for Windows 发布页下载、安装程序哈希验证成功、安装成功。安装程序正常请求管理员授权。 |
| 版本/位置 | `git --version` → `git version 2.56.1.windows.1`；`where.exe git` → `C:\Program Files\Git\cmd\git.exe`。由于安装前启动的会话尚未刷新 PATH，验证命令仅对当前 PowerShell 进程加入该目录；未改 Python/CUDA/PyTorch/VS Code 设置。 |
| 原有仓库 | `Get-ChildItem -Directory/-File -Force -Recurse -Filter '.git'` 在初始化前均无结果。`LiPar-main_new/LiPar-main/` 是普通目录嵌套，不是 Git 子仓库。 |
| 初始化 | 工作区根目录执行 `git init -b main`；`git rev-parse --show-toplevel` 返回该根目录。提交者姓名/邮箱采用用户提供的 `watson.Zhu` / `2364624546@qq.com`，仅用 `git config --local` 设置。 |
| remote | `git remote -v` 无输出；未配置远程。 |

## 首次提交前的实际核验

`00_project_control/git_preflight.py` 重建 `GIT_CANDIDATES.tsv`，109 条候选，合计 540,737 字节；每条都存在且大小匹配，无违反 `.gitignore` 排除范围的路径。使用清单路径显式执行 `git add -- <paths>`，没有使用 `git add -A`。`git diff --cached --name-only` 的 109 条实际暂存路径与候选清单**完全一致**；完整实际暂存路径和每文件大小见本地 `00_project_control/GIT_STAGED_FILES.tsv`（此 TSV 被忽略，不在提交中）。`git diff --cached --stat` 结束摘要：`109 files changed, 11945 insertions(+)`。

`git ls-tree -r -l 001d82aeaf7bbadb262b3d078f8961ccb443f44d` 在提交后验证：**109 个文件、Blob 字节合计 540,737、最大文件 28,518 字节**。被提交路径没有 `ILiPar/` 投稿资料、`.python311/`、`.venv-ilipar-dw/`、`OriginalDataset/`、`PreprocessedData/`、`data_sequential_img/`、`weight_res_seq/`，也没有 CSV、图像、权重、压缩包或安装程序。排除规则见根目录 `.gitignore`；`.gitattributes` 使用 `* -text` 保留源码原始行结束符。

**`git diff --cached --check` 结果：非零。** 默认检查对历史文件 CRLF 的 `\r` 产生大量行尾空白提示；用一次性命令参数 `-c core.whitespace=cr-at-eol` 复查后，剩余 22 条真实行尾空格及 34 条文件末尾空行提示，均在历史源码或既有报告中。进一步仅对该次检查忽略这两类格式提示后，`-c core.whitespace=cr-at-eol,-trailing-space,-blank-at-eof diff --cached --check` 返回 0，没有其他类型错误。为了保留基准原字节，没有清理历史源文件或全局关闭检查。完整原始与 CRLF 感知检查输出分别保存在本地被忽略的 `GIT_DIFF_CHECK.txt`、`GIT_DIFF_CHECK_CRLF.txt`。

## 提交与标签

- 首次提交说明：`Record historical ILiPar code baseline`。
- 首次提交完整 SHA：`001d82aeaf7bbadb262b3d078f8961ccb443f44d`。
- 本地注释标签：`historical-baseline-2026-11-24`；`git rev-list -n 1 historical-baseline-2026-11-24` 返回同一提交 SHA。`git show-ref --tags` 返回标签对象 `9e8cce9c190c4d807ec826ef6e98a86fbff753a1`。
- 基准提交及标签完成后，`git status --short` 无输出；`git remote -v` 无输出。本报告和 `PROJECT_STATE.md` 的事后记录将作为第二次**纯文档提交**保存，标签继续指向首次提交。最终工作树状态须在文档提交后再次核验。

## 未做的操作

未添加远程、未联网推送、未将源码快照 ZIP 放入 Git、未更改历史代码/权重/数据、未训练或重建数据。源码快照仍为 `00_project_control/source_snapshot_2026-11-24.zip`，其 SHA-256 见 `SOURCE_SNAPSHOT_MANIFEST.md` 和 `PROJECT_STATE.md`。
