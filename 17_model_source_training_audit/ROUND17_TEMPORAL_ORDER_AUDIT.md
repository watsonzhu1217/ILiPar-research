# 第17轮时序 Tensor 次序审计

## 源码事实

冻结 v1.0 构建器按27条连续报文、每条9个数值特征写出243个字节，再按 9×9×3 RGB 保存；`data/15_full_build_integrity_gate/stream_build.py:212-220`。PyTorch `transforms.ToTensor()` 把 HWC PNG 转为 CHW，旧预测脚本如 `LiPar-main/new/ST_new/STprediction_new.py:28-29`。STPar 直接 `x.reshape(-1,27,self.input_size)`，见 `LiPar-main/STParNet/par_DW_LSTM4.py:99`；ISTPar 三宽度同样直接 reshape，见 `LiPar-main/new/ST_new/STpar_new.py:175,260,347`。`LiPar-main/BaselineModels/CANet/CANet.py:30` 也存在同类操作。

## 独立编号实验

本轮 `scripts/audit_temporal_tensor_order.py` 创建逐元素唯一的 `27×9` 编号矩阵，按构建器的 HWC 规则写临时 PNG、用 `ToTensor()` 读回，分别测试旧 `reshape(27,9)` 和 `permute(0,2,3,1).reshape(27,9)`。实际结果 `outputs/temporal_order_test.json`：旧 reshape 与原序列 **240/243 元素不相等**，首行变 `[0,3,6,9,12,15,18,21,24]`，原首行是 `[0,1,2,3,4,5,6,7,8]`；先 permute 后 reshape 为 **243/243 相等**。这是人工编号结构实验，不涉及训练或测试集性能。

若原始线性索引 (r=9t+f)（(t=0\ldots26) 报文、(f=0\ldots8) 特征），设 (c=\lfloor r/81\rfloor\)、(p=r\bmod81)，旧 CHW reshape 在位置 `(t,f)` 取到的是原始线性索引 (3p+c)。该式由 HWC→CHW 内存重排推得，与 `outputs/temporal_order_test.json:formula` 和编号实验一致。

## 影响与后续决策

当前时序支路学习的是一种确定性重排后的信号，不能称为严格按原始27条报文顺序输入 GRU/LSTM。原始空间分支仍读取原 9×9×3 像素；错误仅在旧时序 `reshape` 路径。历史 ST/IST 权重是在怎样的实际数据读入流程上产生、是否全都沿用该重排，缺训练元数据，不能断言。若后续为了科研正确性改为真实顺序，需在**新独立实现**和新实验版本中登记，历史权重仍用于旧路径的历史对照；任何新旧结果都不能混作单变量比较。代码与证据见 `ROUND17_MODEL_ARCHITECTURE_AUDIT.md`、`weight_compatibility_results.json`。
