# 三号接收端独立复核 · 2026-12-08

受王千赫委托由 Codex 在独立本机目录执行。原预测和冻结协议均保持原样，没有训练或重新执行 VGGT 推理；本记录不代替康家祥、王千赫、卢瑞林的本人签收。

## 从新输出开始复算

将交接的 00/01/02/04 包解压到同一 `DATA_ROOT`；03 官方归档解到其 `data/eth3d/`。先按交接校验值检查原包，再将以下占位路径替换为本机绝对路径。三个输出目录必须是新的目录。

```bash
python review/evaluate_alignment_sensitivity.py --runs DATA_ROOT/outputs/tum_10 DATA_ROOT/outputs/tum_20 DATA_ROOT/outputs/tum_40 --data-root DATA_ROOT/data/rgbd_dataset_freiburg1_desk --output NEW_ALIGNMENT
python revision_tools/review_real.py --root DATA_ROOT --alignment-root NEW_ALIGNMENT --output NEW_INDEPENDENT
python revision_tools/compare_review_results.py --actual NEW_INDEPENDENT/sensitivity_all.csv --published results/sampling_sensitivity.csv --output NEW_COMPARISON
python revision_tools/check_handoff_contracts.py --root DATA_ROOT --output contracts.json
python revision_tools/verify_trajectory_inputs.py --root DATA_ROOT --output NEW_TRAJECTORY
python revision_tools/verify_handoff.py --root DATA_ROOT --output verification.json --video-backend opencv
python -m pytest -q tests revision_tools/test_review_math.py revision_tools/test_trajectory_inputs.py revision_tools/test_compare_review_results.py
```

OpenCV 后端逐帧解码并核对声明帧数、实际帧数、帧率及 25 秒时长。ffmpeg/ffprobe 仍为默认后端；软件解码不能证明本机播放器交互试播或他人访问已完成。

## 本轮结果

|检查|结果|
|---|---|
|原文件清单|1,673 个列出文件逐项 SHA-256 一致|
|原协议与三采样复算|3 采样 × 3 档；另有跨采样固定共同像素对照，共 18 行、126 行逐帧结果|
|独立实现与新分支|指标最大绝对差 0.0|
|与已发布小表比较|18 行 × 7 项；最大绝对差 8.53e-13，浮点绝对容差 1e-10，像素计数必须完全相等|
|五套原 NPZ/GLB|11 字段全部读取、输入映射、点云与相机反算检查通过|
|40 帧轨迹输入|40/40 关联；最大时间差 13.1421 ms，小于 20 ms；未执行 ATE 拟合|
|Courtyard 视频|OpenCV 完整解码 300 帧，12 fps，25 秒，960×720；另在 QuickTime 原生播放器操作试播|
|CPU 测试|31 passed|

本机环境 Python 3.12、NumPy 2.3.5、OpenCV 4.10.0、Pillow 11.3.0。与原 Linux 环境不同；不要求跨环境浮点末位一致。比较工具按 support/sampler/input_frames 定位行，拒绝重复键、缺项、非有限值及像素数差异。

原协议 RMSE 161.38/158.58/158.28 mm，AbsRel 4.209/4.078/4.178%。所有六种采样与支持域组合均保持 RMSE 40 < 20 < 10、AbsRel 20 < 40 < 10。采样变化属于评价口径变化，不能当作模型改善。

本轮补齐接收端复算入口、可机读的发布表核对及无 ffmpeg 环境的视频检查。私有交接包另含两张困难帧的 RGB/GT/20 与 40 帧深度/误差/共同 mask、原始数值、轨迹轻量副本、试播记录和第 5–9 页采用说明。原有二号真实复核产物经独立验证后复用，未冒称首次生成。

本轮未开展新片段、关键帧策略或重新推理。这些需要另行安排 GPU 资源；现有数据上的 ATE、可选置信度分析及第 10–12 页合版属于四号后续范围，不应写成因服务器不可用而未完成。多人签收仍由本人确认。
