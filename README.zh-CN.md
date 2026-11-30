# ChainWDP

ChainWDP 面向医疗机构间的隐私协同建模，将带隐私预算的本地训练、累计风险驱动的抽样重放审计与链上纳入控制结合起来。各机构采用 Poisson 采样执行 FedWDP，审计方验证已承诺的训练片段，智能合约记录预算消耗、审计结论和聚合结果。

审计策略联合选择客户端抽查概率与重放片段数，通过反向递推控制违规客户端被剔除前的最坏期望累计会计包络增量。

## 目录

| 目录 | 内容 |
| --- | --- |
| `src/chainwdp/` | 训练、隐私会计、审计规划、承诺与重放 |
| `src/chainwdp/chain/` | Solidity 合约、本地 EVM 接口及签名 RPC 适配器 |
| `configs/` | BloodMNIST、PathMNIST 配置 |
| `tests/` | 密码原语、隐私会计、训练重放与合约测试 |
| `docs/` | 方法说明和链上接口 |

仓库保留运行方案所需的代码、配置、测试和说明。数据集、模型、实验结果与过程记录不纳入版本管理。

## 安装与验证

使用 Python 3.12。完整训练建议使用 CUDA；CPU 可以运行组件测试和小规模验证。

```sh
python -m venv .venv
# PowerShell 激活环境：.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import solcx; solcx.install_solc('0.8.29')"
python -m pytest -q
python -m chainwdp smoke
```

GPU 环境先安装相应的 PyTorch 2.7.1 CUDA 版本，再安装项目依赖。训练内核与小规模验证支持 Windows 和 Linux；持久化训练使用 Windows DPAPI 保护当前系统账户下的私密重放材料。

## 运行

```sh
python -m chainwdp download --dataset bloodmnist --data-dir data
python -m chainwdp download --dataset pathmnist --data-dir data
python -m chainwdp train --config configs/bloodmnist.json --data-dir data --device cuda --out outputs/blood
python -m chainwdp train --config configs/pathmnist.json --data-dir data --device cuda --out outputs/path
```

两个配置均采用 10 个机构、200 轮通信、每轮 5 个本地步骤、期望批量 128，记录替换邻接下的隐私目标为 ε = 10、δ = 10⁻⁵。本地模型使用系数为 0.1 的 Wasserstein 正则，并在逐记录裁剪前计入梯度。验证集类别频率作为公开辅助先验，测试时直接使用模型原始 logits。

设置 `--attack fixed` 可启用固定位置持续偏离：客户端 0 从第 101 轮起，在片段 3 将噪声缩小至一半。`--attack rotating` 将偏离位置依次轮换为 3、4、0、1、2。片段编号从 0 开始。`--method uniform`、`--method pol_lite`、`--method full_replay` 分别选择相应的重放对照策略。

每次训练使用独立输出目录。追加 `--resume` 可从检查点继续；程序会检查配置、代码摘要、设备和数据标识。结果保存在指定目录，私密根材料与承诺数据库保存在 `%LOCALAPPDATA%/ChainWDP/private/release`。

训练入口在单进程内运行机构、协调方和保密审计方。链上合约通过本地 EVM 测试或 RPC 适配器单独执行，接口和交易顺序见 [docs/chain.md](docs/chain.md)。每个合规训练任务独立进行隐私核算，重放记录、VRF 证明和噪声种子仅供保密审计使用。
