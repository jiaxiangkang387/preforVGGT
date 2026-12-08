# preforVGGT

VGGT-1B 的 TUM 深度评价与 ETH3D Courtyard 三维重建复现代码。使用公开预训练权重，不训练模型。

仓库可直接 clone；组员通过 Fork → 分支 → Pull Request 协作，见 [CONTRIBUTING.md](CONTRIBUTING.md)。完整原图、模型预测、PPT 和离线视频通过组内云盘交接，不加入 Git 历史。

## 快速检查（无需 GPU）

```bash
git clone https://github.com/jiaxiangkang387/preforVGGT.git
cd preforVGGT
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m pytest -q tests revision_tools/test_review_math.py
```

Windows 激活命令为 `.venv\Scripts\Activate.ps1`。测试不需要下载权重或原始数据。20 项 CPU 检查与三采样集成检查已在独立代码目录通过。CI 模板保存在 `.github/ci-templates/tests.yml`，目前未启用自动 Actions；提交 PR 前请运行上述测试。

## 代码入口

|文件|用途|
|---|---|
|prepare_tum.py|按时间匹配 RGB/深度，固定 6–16 秒片段与嵌套 10/20/40 帧|
|run_vggt.py|官方 VGGT 推理，记录帧 ID、相机、深度、点云、时间与显存|
|evaluate_depth.py|固定 3 帧拟合尺度、7 帧评价的原协议|
|review/evaluate_alignment_sensitivity.py|三种真实深度参考采样对照，支持数据路径重映射|
|review/baseline_code/|冻结的评价源码；保留作采样复核基线|
|revision_tools/review_real.py|独立数值复算、共同像素和困难帧图|
|revision_tools/compare_review_results.py|按协议键核对接收端复算与已发布的 18 行小型结果表|
|revision_tools/render_courtyard.py|同次实际点云、相机及离线旋转素材|
|revision_tools/verify_handoff.py|检查 NPZ 字段、输入图像、GLB、相机和视频|
|revision_tools/verify_trajectory_inputs.py|复验正式 40 帧相机和真值关联，导出无损轻量姿态副本|
|revision_tools/check_handoff_contracts.py|核对冻结清单、原图、性能表、采样分支和共同掩膜|
|revision_tools/render_tum_cameras.py|从同次 GLB 和内外参生成室内相机叠加检查图|

12 月 8 日补充交接的使用方法见 [HANDOFF_20261208.md](HANDOFF_20261208.md)。新增工具只检查已保存的数据，不进行 ATE 拟合或重新推理。新增 6 项测试的命令是 `python -m pytest -q tests revision_tools/test_review_math.py revision_tools/test_trajectory_inputs.py`。

## 已完成的实测范围

TUM freiburg1_desk 固定片段，10/20/40 帧的正式 RMSE 分别为 161.38/158.58/158.28 mm。20→40 帧 forward 耗时变为 2.41 倍，而 RMSE 仅下降约 0.30 mm，AbsRel 上升约 0.100 个百分点。这个片段不能证明通用最优帧数。

三种参考采样均从真实 NPZ 与 uint16 PNG 复算；固定跨采样共同像素后另作比较。三种采样下 RMSE 排名均为 40 < 20 < 10，AbsRel 均为 20 < 40 < 10。正文保留冻结协议，敏感性结果分开报告；小型结果 CSV 在 [results/](results/)。

Courtyard 全 38 张去畸变图已完成联合推理，输入 38×3×350×518、BF16，warmup 1、测量 1。forward 2.4469 s，含加载预处理保存 52.55 s，峰值 allocated 10.008 GiB。与 TUM 不同机器、不同重复次数，不混作同机成本对照。

输出是任意尺度的彩色点云和估计相机；不是闭合网格或 3DGS。静态图像序号不是时间轨迹。TUM 指标不能用作 Courtyard 的深度或 ATE 成绩。

## 用交接包重算

将组内 00/01/02/04 ZIP 解压到同一项目根目录；03 Courtyard 官方 7z 解到 `data/eth3d/`。按包中的 SHA256 清单核验。代码仓库不保存机器绝对路径的实验 manifest，实际冻结清单在数据包中。

```bash
python -m pip install -r requirements-review.txt
python review/evaluate_alignment_sensitivity.py --runs outputs/tum_10 outputs/tum_20 outputs/tum_40 --data-root data/rgbd_dataset_freiburg1_desk --output rerun_alignment
python revision_tools/remap_manifests.py --root . --output relocated_manifests
```

原始 NPZ/config/manifest 保留运行时路径作为证据；复算入口用 `--data-root` 定位本机 PNG，不修改原 NPZ。`review_real.py` 可通过 `--alignment-root` 核对本机新生成的分支结果；省略时沿用交接包的历史目录。`verify_handoff.py` 默认使用 ffmpeg/ffprobe，也可显式选 `--video-backend opencv` 完整解码视频。两种方式均不代替播放器实际试播。

12 月 8 日三号接收端独立复核的命令、数值容差与职责边界见 [ROLE3_REVIEW_20261208.md](ROLE3_REVIEW_20261208.md)。31 项 CPU 测试通过；公开仓库仅增加脚本与小型数值比较，真实输入、预测、困难帧及汇报材料仍通过组内云盘交付。

## GPU 推理准备

建议沿用 Python 3.10 的项目虚拟环境。原实测环境的精确包版本保存在 `environment/inference-lock-140.txt`，该文件是环境记录，不保证所有系统都可直接一次安装。

```bash
git clone https://github.com/facebookresearch/vggt.git vendor/vggt
git -C vendor/vggt checkout a288dd0f14786c93483e45524328726ab7b1b4ce
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r vendor/vggt/requirements.txt
python -m pip install -r requirements-review.txt
```

从官方 VGGT 仓库指引获取模型，放入 `weights/vggt-1b/model.pt`。本次权重 SHA256 为 `d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0`，推理入口会核验。确认获准且空闲的 GPU 后：

```bash
CUDA_VISIBLE_DEVICES=YOUR_GPU python run_vggt.py --manifest relocated_manifests/manifest_eth3d_courtyard.csv --output-dir outputs/courtyard_new_run --precision bf16 --warmup 1 --repeats 1 --export-glb
```

始终写入新运行目录。参考深度与校准文件不作为模型输入。实际性能以各 run 的 config、performance 和 inference.log 为准。

## 来源与边界

- [VGGT 官方代码](https://github.com/facebookresearch/vggt)，官方源代码与模型各遵循其上游授权。本仓库不重新分发其权重或改变授权。
- [ETH3D 数据集](https://www.eth3d.net/datasets)，[Courtyard 原始归档](https://www.eth3d.net/data/courtyard_dslr_undistorted.7z)。
- [TUM RGB-D 数据集](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)。

本仓库完成推理、深度复核和素材生成范围；轨迹 ATE/RPE 和全组展示合版不包含在当前完成声明中。
