# GIT_SETUP_PLAN

## 已完成的安全检查

- `Get-Command git -ErrorAction SilentlyContinue`、`where.exe git` 均没有返回可执行文件；常见 `C:\Program Files\Git\{bin,cmd}\git.exe` 等路径也不存在。`winget list --id Git.Git --exact --accept-source-agreements` 没有列出安装项。本机 Git 初始化当前**阻塞**。
- `Get-ChildItem -Directory -Force -Recurse -Filter '.git'` 与同名文件查询没有发现现存 `.git`。`LiPar-main_new/LiPar-main/` 是已知源码目录嵌套，不是 Git 子模块；保持原始结构。
- 已建立 `.gitignore` 的允许清单与大资产目录/扩展名排除，并用 `.gitattributes` 的 `* -text` 防止 Git 换行转换。独立脚本 `git_preflight.py` 生成完整的**拟跟踪**清单 `GIT_CANDIDATES.tsv`，逐项列出相对路径和字节数。这不是暂存区清单；不能把它当作已经执行 `git add` 的证据。
- `rg -n -i '(password|api[_-]?key|secret|private[_-]?key|access[_-]?token|bearer\s+)'` 在拟纳入的 Python/Markdown/JSON 范围未命中。它只是一轮关键词筛查，不是敏感信息的形式化证明。

## 本地初始化步骤（Git 可用后，尚未执行）

1. 在工作区根目录验证 `git --version`，再次检查根及两棵源码树是否出现 `.git`；出现则暂停，不覆盖、不嵌套初始化。
2. 重跑 `& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\00_project_control\git_preflight.py'`，查看 `GIT_CANDIDATES.tsv` 全部相对路径和大小；检查没有数据、权重、环境、安装包、ZIP、历史投稿内容或超过安全阈值的文件。
3. 执行根目录 `git init`。用清单路径**显式暂存**，不要执行无筛选的 `git add -A`。再运行 `git diff --cached --name-only`、`git diff --cached --stat`、`git diff --cached --check` 和逐文件大小查询；将完整暂存清单与 `GIT_CANDIDATES.tsv` 比对，出现额外文件即停止并清理暂存区（不删除工作树文件）。
4. 确认本地 Git 提交身份后创建首次提交，例如 `git commit -m "Record historical ILiPar code baseline"`。记录 `git rev-parse HEAD` 完整 SHA 和 `git status --short`。
5. 创建本地标签 `git tag -a historical-baseline-2026-11-24 -m "Historical code baseline"`，用 `git tag --list` 和 `git show-ref --tags` 核验。**不添加 remote，不 push。**

## 拟跟踪与排除范围

拟跟踪：`LiPar-main/` 与 `LiPar-main_new/LiPar-main/` 下的 Python 源码、README/小型配置，根部独立 `dwpar_smoke_test.py`，`00_project_control/` 与 `01_legacy_audit/`–`04_data_split_audit/` 的 Markdown 和独立 Python 脚本，以及 `.gitignore`/`.gitattributes`。完整路径和大小以 `GIT_CANDIDATES.tsv` 为准。

排除：`.python311/`、`.venv-ilipar-dw/`、`.vscode/`、`ILiPar/` 投稿资料、`**/OriginalDataset/`、`**/PreprocessedData/`、`**/data_sequential_img/`、`**/weight_res_seq/`、所有权重/图片/CSV/压缩包/安装程序/Office/PDF/缓存/生成清单 TSV。规则见根部 `.gitignore`。源码 ZIP `00_project_control/source_snapshot_2026-11-24.zip` 因 `.zip` 排除。

## 阻塞与完成定义

当前没有 Git 可执行文件，因此没有 Git 仓库、暂存区、commit ID 或标签。只有安装/提供 Git 后，且完整暂存清单与大小经复核，才能执行提交。任何新发现的已有仓库、嵌套 `.git`、超预期大文件或敏感资产都要求暂停并报告，不进行强制处理。

## 进度补记（2026-11-24）

此文件上方记录的是安装前方案，保留原文作历史证据。现已由 `winget install --id Git.Git -e --source winget` 成功安装 Git for Windows 2.56.1，程序位于 `C:\Program Files\Git\cmd\git.exe`。安装前后均未发现工作区内的 `.git`。后续仅待实际暂存检查与用户提供提交者身份；本补记写入时尚无 commit 或标签。
