# ILiPar 正式全量构建执行报告

## 结论与范围

**FULL BUILD COMPLETED — AWAITING CHATGPT REVIEW**

本次仅执行冻结协议 `ILiPar-B-C-v1.0` 的正式数据构建与独立复核。构建器生成 509,835 张 9×9×3 PNG；其内置独立验证和随后单独执行的只读独立复核均通过。此结果证明数据构建及验证链路完成，不代表任何模型性能结果。未训练模型、修改算法、提交或推送 Git。

## 版本、输入与运行命令

| 项目 | 记录 |
| --- | --- |
| 分支 | `data/15-full-build-integrity-gate` |
| HEAD | `d8fdb92d03da80c8abf6599b81f264de43104dc9` |
| 父提交 | `d329c873cc6526ad76e359fe9edca732bd4af053` |
| 冻结配置 | `11_dataset_builder_pilot/frozen_protocol_v1.json` |
| 配置 SHA-256 | `c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6` |
| 协议版本 | `ILiPar-B-C-v1.0` |
| Python | `C:\Users\23646\Desktop\各种改稿\ILiPar\.venv-ilipar-dw\Scripts\python.exe` |
| run_id | `ilipar-bc-v1-full-20261127-223453` |
| 输出目录 | `data/15_full_build_integrity_gate/outputs/ilipar-bc-v1-full-20261127-223453/` |

运行前确认本地分支、HEAD、父提交和干净工作区符合要求；`git ls-remote` 核对远端第 15 轮 `d8fdb92d03da80c8abf6599b81f264de43104dc9`、第 14 轮 `d329c873cc6526ad76e359fe9edca732bd4af053`、`main` `15a35b9944cc11ed698324566dcc13b9481a8dac`。`preflight('full')` 使用第 15 轮原始源码通过五份原始 CSV、五份窗口 TSV、配置 SHA、来源计数、15 格数量和磁盘检查。完整 SHA 与计数存于本目录 `run_meta.json` 的 `preflight` 字段；本次没有更改预期值。构建前此 run_id 目录不存在。

| 来源 | 原始 CSV SHA-256 | 窗口 TSV SHA-256 |
| --- | --- | --- |
| normal | `efde17721247cdc02884691cbc4c42fe68c9f350cb298f90488dd1d1d0158bf0` | `8cec10efb30f06e3a8eb1147559e5d58fafea786a461395b7ea4307f847b66cb` |
| dos | `09bf3136647b1d846d13c374f26208f06ffeba18369093fc57c8076fc56b795e` | `b8c2e22eb9e2dc04cb8523195faf3cc8bff1dcd0059a7b5d25697d6b6c1f3a54` |
| fuzzy | `a0e78dff6365a1ad3d314973f1ac5879b57f9b80c40eb07b1e3bbe4aeddaecfe` | `a08638992742938daf3a25a7e591b113c350627669c14b00b6ac51b36afa6f49` |
| gear | `b4eba43605fff337117ff30e13c33f63b56eec3b00927c8bccb31192df3bee23` | `31f546efe1889bcb0c8ff057d9d3807f940e0604cde493dab4660cc9ad36990f` |
| rpm | `6718c6cb0a5fe6bdf0e966a680f1d6d7d79c063d603254d6118c16aaeb74974d` | `573347c7198b41af3d3b6eca1b1a1318b2dfab1938f051eb1f2f706b8cd51e` |

正式执行命令：

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B data/15_full_build_integrity_gate/stream_build.py --mode full --run-id ilipar-bc-v1-full-20261127-223453 --allow-full
```

只读再次复核命令：

```powershell
& '.\.venv-ilipar-dw\Scripts\python.exe' -B -c "import sys,json; from pathlib import Path; sys.path.insert(0,str(Path('data/15_full_build_integrity_gate').resolve())); import independent_verify as v; result=v.verify_run(Path('data/15_full_build_integrity_gate/outputs/ilipar-bc-v1-full-20261127-223453'), require_complete=True); print(json.dumps(result, ensure_ascii=False, indent=2))"
```

## 时间、资源与日志

| 项目 | 结果 |
| --- | ---: |
| 构建开始，本地时间 UTC+08:00 | 2026-11-27 22:35:24 |
| 构建结束，本地时间 UTC+08:00 | 2026-11-27 23:21:33 |
| 构建命令退出码 | 0 |
| 命令墙钟耗时 | 2,768.541 秒 |
| 构建器内部耗时 | 2,765.089 秒 |
| 内置独立验证耗时 | 707.084 秒 |
| 平均全流程速度 | 184.383 张/秒 |
| 构建进程峰值工作集 | 848,375,808 字节，约 809.074 MiB |
| 单独只读复核时间 | 23:22:04–23:34:46，762.085 秒，退出码 0 |
| C 盘预检可用空间 | 168,619,769,856 字节 |
| 最低要求 | 6,442,450,944 字节，即 6 GiB |
| 复核后 C 盘可用空间 | 166,999,674,880 字节，约 155.531 GiB |
| 前后可用空间差值 | 1,620,094,976 字节，约 1.509 GiB |
| 输出卷 | `C:\` |
| PNG 压缩文件逻辑字节数 | 131,109,934 |
| manifest 字节数 | 910,284,916 |

前后可用空间差值是同一共享卷的观测值，不单独等同于本目录的实际分配空间。构建 stdout、stderr 与命令时间记录保存在 `outputs/` 下同名的 `.stdout.log`、`.stderr.log`、`.execution.txt` 文件；构建 stderr 为 0 字节。第二次复核结果在本目录 `independent_recheck.json`，其 stderr 日志为 0 字节。

## 独立验证与数量

构建器 `verification.json` 和单独执行的 `independent_recheck.json` 一致：`verified_images=509835`、`complete_target_met=true`、`all_pixels_labels_splits_exact=true`、`short_DLC_images=174194`，逐图元数据均已核验。完整覆盖结果：预期窗口 509,835、manifest 记录 509,835、精确匹配 509,835；缺失、重复、额外、身份替换、顺序错误均为 0。独立验证器也检查目录中的 PNG 总数与 509,835 条验证记录一致。15 格实际数量与冻结配置的 `expected_cell_counts` 完全一致：

| split | normal | dos | fuzzy | gear | rpm | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 164,301 | 25,303 | 32,550 | 41,765 | 45,076 | 308,995 |
| val | 56,110 | 7,575 | 6,929 | 13,658 | 15,194 | 99,466 |
| test | 58,073 | 6,870 | 7,849 | 13,465 | 15,117 | 101,374 |
| 合计 | 278,484 | 39,748 | 47,328 | 68,888 | 75,387 | 509,835 |

## 状态文件及 SHA-256

| 文件 | 状态 | SHA-256 |
| --- | --- | --- |
| `run_meta.json` | 存在 | `585eb68244984c101ce663bd248af2548abfff901e41fd6c41edc42b0bd0244a` |
| `manifest.jsonl` | 存在 | `2bbbe75dc762093cc3810dd0455f30adb98fd9ccedc01317270d11a7ee3a842d` |
| `verification.json` | 存在 | `188e58b463efac5f5909659671b89c63ce3ba2eea29ca95b102abc642cda4ecf` |
| `COMPLETE.json` | 存在 | `3fb86bd6fcf9e77baf8046eb9ab2f7f57db26fed48edfa892b17dcb0a9ff58c0` |
| `BOUNDED_COMPLETE.json` | 不存在 | — |
| `INCOMPLETE` | 不存在 | — |
| `failure.json` | 不存在 | — |

`COMPLETE.json` 由构建器在独立验证通过后自行生成；未手工创建或修改。最终 `git status --porcelain=v1 --untracked-files=all` 为空，分支与 HEAD 保持原值。本次正式构建仅执行一次，没有复用或重试 run_id；没有后续训练、推理准确率测试或第 16 轮实验。

**FULL BUILD COMPLETED — AWAITING CHATGPT REVIEW**
