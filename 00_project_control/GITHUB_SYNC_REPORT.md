# GITHUB_SYNC_REPORT

日期：2026-11-24。状态：**本地 main 与历史基准标签已推送到用户确认的 Private GitHub 仓库，远端引用核验通过。** 本报告记录首次源码同步，并单独作为后续文档提交。下方“尚未推送”等语句属于首次推送前的历史检查记录。

## 同步完成后的实际结果

| 项目 | 验证结果 |
|---|---|
| 远端 | `origin` 的 fetch/push 地址均为 `https://github.com/watsonzhu1217/ILiPar-research.git`（`git remote -v`）。Private 属性依据用户转述的 GitHub 已认证 API：`visibility=private`；推送前本机认证 `git ls-remote --heads --tags` 退出码 0、引用数 0。 |
| 推送 | `git push -u origin main` 返回 `[new branch] main -> main`；`git push origin historical-baseline-2026-11-24` 返回 `[new tag]`。未使用 force push、未重写历史。用户在本轮明确同意已有提交邮箱及本机路径进入该 Private 远端，并同意执行推送。 |
| 本地 HEAD / 远端 main / 远端 HEAD | 三者均为 `7e461e8c98f3ca9d30efebbc71ae08a4c9651073`。远端 `git ls-remote --symref origin HEAD refs/heads/main ...` 同时返回 `ref: refs/heads/main HEAD`、该 SHA 对应 `HEAD` 与 `refs/heads/main`；本地 `git rev-parse HEAD` 返回相同 SHA。 |
| 历史基准标签 | 远端注释标签对象为 `9e8cce9c190c4d807ec826ef6e98a86fbff753a1`，远端 `refs/tags/historical-baseline-2026-11-24^{}` 解引用到 `001d82aeaf7bbadb262b3d078f8961ccb443f44d`，与本地标签目标一致。 |
| 首次源码同步后的本地状态 | `git branch -vv` 显示 `main 7e461e8 [origin/main]`。当时 `git status --short` 只显示 `?? 00_project_control/GITHUB_SYNC_REPORT.md`，所以本报告没有进入首次源码同步的 HEAD。原始源码、数据、模型权重未改动。 |

本报告作为单独的文档提交同步。该文档提交的完整 SHA 不能自写入同一提交的文件内容；请用 `git log -1 --format=%H` 获取，并用 `git ls-remote origin HEAD refs/heads/main` 核对，实际 SHA 也记录在本轮操作结果中。后续正式实验在 `00_project_control/EXPERIMENT_REGISTRY.md` 记录 Git commit；重要模型结构修改优先用独立实验分支和 Pull Request，附修改前后 diff，待科研方案审核后合并。

## 推送前检查记录（保留历史）

## 目标与本地状态

| 项目 | 实际结果与核验命令 |
|---|---|
| 目标仓库 | 用户提供的 HTTPS：`https://github.com/watsonzhu1217/ILiPar-research.git`；SSH：`git@github.com:watsonzhu1217/ILiPar-research.git`。两者表示同一目标；计划使用已完成 GCM 浏览器认证的 HTTPS。 |
| 本地分支 / HEAD | `git branch --show-current` → `main`；`git rev-parse HEAD` → `7e461e8c98f3ca9d30efebbc71ae08a4c9651073`。 |
| 历史标签 | `git rev-list -n 1 historical-baseline-2026-11-24` → `001d82aeaf7bbadb262b3d078f8961ccb443f44d`。 |
| 历史长度 | `git rev-list --count --all` → 2 个提交。 |
| 工作树 / remote | `git remote -v` 仍为空。本报告为本地未跟踪文件（`git status --short` 显示 `?? 00_project_control/GITHUB_SYNC_REPORT.md`），当前 HEAD 不变。 |

## 远端与认证核验

**Private：**用户转述 ChatGPT 对同一目标仓库的 GitHub 已认证 API 结果为 `visibility=private`、`size=0`、无 `main`、文件查询 404、提交查询 409。此为用户提供的已认证核验证据；本机未单独调用 GitHub 仓库 API。**远端为空：**本机 GCM 浏览器认证完成后，`git ls-remote --heads --tags https://github.com/watsonzhu1217/ILiPar-research.git` 退出码 0、返回引用数 0，与上述证据一致。尚未执行 `git remote add` 或 `git push`。

网络与身份问题已分开定位：

1. Codex 进程的 `HTTP_PROXY`、`HTTPS_PROXY`、`ALL_PROXY`、`GIT_HTTP_PROXY`、`GIT_HTTPS_PROXY` 指向 `http://127.0.0.1:9`；用户与机器级环境变量均未设置这些项。沙箱内直接 `git ls-remote` 报无法连接该代理，正常网络权限下沿用这些进程变量时仍发生连接重置。这是执行进程的代理限制，不能据此断言 Windows 系统代理故障。
2. `netsh winhttp show proxy` 显示 WinHTTP 直连；当前用户 WinINET 设置为 `ProxyEnable=1`、`ProxyServer=127.0.0.1:12000`。只在一条只读请求中显式指定该现有代理，`Invoke-WebRequest https://github.com -Proxy http://127.0.0.1:12000` 返回 HTTP 200。因此已确认系统现有代理至少可访问 GitHub；没有更改全局代理、网络或 TLS 设置。
3. 最初 `git credential-manager github list` 没有账号；通过现有系统代理进行非交互 `git ls-remote` 时收到 `Cannot prompt because user interactivity has been disabled`，说明当时传输已连通但缺凭据。Git Credential Manager 版本 `2.9.1`，本机帮助列出 `github login --browser`；执行该命令通过浏览器完成认证，退出码 0。随后 `git credential-manager github list` 仅显示账号 `watsonzhu1217`，没有打印、保存到项目或索取密码/Personal Access Token。
4. 认证后只在该 PowerShell 进程中将代理变量设为 Windows 已配置的 `http://127.0.0.1:12000`，并以禁用提示的方式重跑 `git ls-remote --heads --tags`：退出码 0、`ref_count=0`。本地复核 `main`、HEAD `7e461e8c98f3ca9d30efebbc71ae08a4c9651073`、标签目标 `001d82aeaf7bbadb262b3d078f8961ccb443f44d`、`remote_count=0`，均符合预期。进程级代理设置未写入 Git、Windows 用户或机器配置。

若需在普通 Windows PowerShell 重复这个**只读**测试，可复制以下命令。变量仅作用于当前 PowerShell 进程；浏览器认证已成功时，登录命令可跳过。浏览器中只在 GitHub 官方页面完成认证，不向他人发送密码或令牌。

```powershell
$gitExe = 'C:\Program Files\Git\cmd\git.exe'
$proxyUrl = 'http://127.0.0.1:12000'
$env:HTTPS_PROXY = $proxyUrl
$env:HTTP_PROXY = $proxyUrl
$env:ALL_PROXY = $proxyUrl
$env:GIT_HTTPS_PROXY = $proxyUrl
$env:GIT_HTTP_PROXY = $proxyUrl
& $gitExe credential-manager github login --browser
& $gitExe ls-remote --heads --tags 'https://github.com/watsonzhu1217/ILiPar-research.git'
```

## 已有两次提交的保密检查

对 `git rev-list --all` 的两个提交分别用 `git ls-tree -r -l` 核查，当前 HEAD 为 110 个文件、总 Blob 字节 545,493、最大单文件 28,518 字节；基准提交为 109 个文件、总 Blob 字节 540,737。两次提交的路径均无 `ILiPar/` 投稿资料、`OriginalDataset/`、`PreprocessedData/`、`data_sequential_img/`、`weight_res_seq/`、`.venv`、`.python311`，亦无 CSV、图片、权重、压缩包、安装程序、PDF、Office 文档、证书或私钥文件。`git ls-files` 的文件路径检查与全部历史 Git Blob 扫描均未发现这些路径或扩展名。

对历史中 88 个唯一 Blob（合计 448,044 字节）做只读模式扫描：未发现私钥 PEM 标记、GitHub token 常见前缀、云密钥形态、OpenAI token 形态或带账号密码的 URL。**这不是所有敏感信息不存在的绝对证明。**已证实的个人信息是两次提交的 author/committer 元数据含用户提供的 Git 邮箱；`00_project_control/GIT_INITIALIZATION_REPORT.md`、`00_project_control/PROJECT_STATE.md` 文本中也有该邮箱；上述两份文件及 `02_reproduction_plan/ENVIRONMENT_STATUS.md`、`03_dwpar_smoke/ENVIRONMENT_VALIDATION.md` 中还出现本机用户目录路径。若这些信息不适合上传，即使仓库为 Private 也不能按现有历史直接推送；本轮禁止重写历史，因此需先由用户决定是否接受这些信息进入私有远端。

## 拟执行的命令（尚未执行）

目前 Private 有用户提供的已认证 API 核验、远端空引用已由本机验证、HTTPS 和 GCM 已可用。只有在**用户明确同意现有提交元数据中的邮箱及报告中的本机路径上传至该 Private 仓库，并再次确认执行推送**后，才依次执行：

```powershell
git remote add origin https://github.com/watsonzhu1217/ILiPar-research.git
git push -u origin main
git push origin historical-baseline-2026-11-24
git ls-remote origin HEAD refs/heads/main refs/tags/historical-baseline-2026-11-24
```

执行上述 Git 命令的 PowerShell 进程需使用当前 Windows 已有代理 `127.0.0.1:12000`；不改全局代理，不使用 force push。推送前再用认证后的 `git ls-remote` 确认空引用。推送后应将远端 `refs/heads/main` 和远端 `HEAD` 的完整 SHA 与本地 `git rev-parse HEAD` 比较，并确认注释标签及其 peeled commit 与本地 `001d82aeaf7bbadb262b3d078f8961ccb443f44d` 一致。若远端已有提交、分支或标签，停止并审查，不覆盖、不强推。更新本报告为实际验证结果时，单独记录对应 Git commit；后续正式实验均在 `EXPERIMENT_REGISTRY.md` 记录 commit，重要结构修改采用独立实验分支和 Pull Request，提供 diff 并待科研方案审核后合并。

## 尚待解决

1. 用户是否接受已有 Git 历史中提交邮箱及项目报告中的本机路径进入私有远端，并明确确认执行上述 `remote add`、`push` 命令。
2. 推送尚未发生，故远端 HEAD 与本地 HEAD **尚不能验证为一致**；完成后须填入真实结果，不提前标记同步成功。
