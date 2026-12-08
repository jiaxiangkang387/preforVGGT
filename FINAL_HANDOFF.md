# GitHub 最终联合交接 · 20261208_0952_V2

更新：2026-12-08。统一入口改为 GitHub；代码通过 clone/PR 协作，全部交接附件从本次 Release 下载，接收人无需访问交大云盘。此索引联合定位康家祥二号原始包、自检，以及王千赫三号 R1 的真实复核和采用版；不代填任何成员本人签收。

## 40 帧 ATE

**[本目录：逐个文件可直接下载](https://github.com/jiaxiangkang387/preforVGGT/releases/tag/handoff-20261208-v2)**。点击下面文件链接即可单独下载；无需先下载 ZIP。运行标识 `tum_40`，实际目录 `outputs/tum_40`，40 帧一次正式推理；原配置没有另造 UUID，本索引用完整 NPZ 的 SHA-256 固定该次运行。

|单独下载文件|字节数|SHA-256|
|---|---:|---|
| [tum_40_pose_only.npz](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/tum_40_pose_only.npz) | 2989 | `26cf98d61ede554591ffa6e8213edd8a8126d472a207a82b85e6737a7546568f` |
| [tum_40_camera_only.npz](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/tum_40_camera_only.npz) | 3968 | `57678bd8e4735e71b388567eccdd540f184196da7d88edcb728b8c918590875f` |
| [tum_40_manifest.csv](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/tum_40_manifest.csv) | 10642 | `79ffaf26a5f2436050b428d380bc35c633110cb4abf5e3d34e469d80bc0bba39` |
| [tum_40_config.json](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/tum_40_config.json) | 14315 | `a40923fe3ef6ccb451788ba58296c58c891b3f130371ff6a004b8ad780078281` |
| [tum_40_groundtruth.txt](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/tum_40_groundtruth.txt) | 158143 | `48c4fa61f5d78310ea579f404d31d296738c4210c19c2bdac4a5cdf6bff50831` |
| [tum_40_association_40.csv](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/tum_40_association_40.csv) | 3333 | `d5f03bdde14f275708eb1e1c575c8d28b46f98ae632546d09b621d20761378a8` |
| [tum_40_trajectory_input_check.json](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/tum_40_trajectory_input_check.json) | 6393 | `7f9b27bf165d98c1afb509ac95e500143190fcb135526b529e5a59e88e11bcf7` |

`pose_only` 为 extrinsic(float32,40×3×4)、frame_ids(U17,40)、rgb_timestamps(float64,40)；camera_only 另含 intrinsic(float32,40×3×3)、input_width=518、input_height=392。与完整 NPZ 逐字段 dtype、顺序、数值一致，并与三号独立导出的轻量数组一致。world→camera，C=-Rᵀt；模型原始任意尺度，未做 Sim(3) 或深度缩放。40/40 时间关联，20 ms 门限内最大差 13.1421 ms。**这里只交 ATE 输入，正式 ATE 仍由四号计算。**

同次原件（以下路径均可从对应分包取出；全 NPZ 体积较大，继续放原02包）：

|原件位置|字节数|SHA-256|
|---|---:|---|
| `02_TUM_runs.zip → outputs/tum_40/predictions.npz` | 278591910 | `ed548d11441ee316c90ec1f65136eef9fe5c201d99d125bb89ccc5f2267c4474` |
| `02_TUM_runs.zip → outputs/tum_40/manifest.csv` | 10642 | `79ffaf26a5f2436050b428d380bc35c633110cb4abf5e3d34e469d80bc0bba39` |
| `02_TUM_runs.zip → outputs/tum_40/config.json` | 14315 | `a40923fe3ef6ccb451788ba58296c58c891b3f130371ff6a004b8ad780078281` |
| `00_materials_code.zip → manifests/manifest_40.csv` | 10642 | `79ffaf26a5f2436050b428d380bc35c633110cb4abf5e3d34e469d80bc0bba39` |
| `01_TUM_inputs.zip → data/rgbd_dataset_freiburg1_desk/groundtruth.txt` | 158143 | `48c4fa61f5d78310ea579f404d31d296738c4210c19c2bdac4a5cdf6bff50831` |

## Courtyard 第 11 页

正式运行 `eth3d_courtyard_n38_run01`，完整 38 张官方去畸变图、同一次预测与显示产物。本目录以下文件均可单独下载。页面采用：输入拼图作来源，全景作主图，detail 局部与 cameras 相机叠加作辅图，播放 [courtyard_orbit_25s.mp4](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/courtyard_orbit_25s.mp4)。

|单独下载文件|字节数|SHA-256|
|---|---:|---|
| [input_contact_sheet.png](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/input_contact_sheet.png) | 2093768 | `96544a506eb01ad62fda18f8ef1f728645464bb2d81ae90b2eb71dead6c2150c` |
| [courtyard_overview.png](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/courtyard_overview.png) | 571642 | `991a0469bf4f6a2d2e615fb917a21077c2dfd43d956be6ecd803605c3f303070` |
| [courtyard_detail.png](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/courtyard_detail.png) | 832008 | `15a71dbdae577144a94cb9fc7d56b0bf98dc4d5a4405f3c32dfdfc31f39e91d2` |
| [courtyard_cameras.png](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/courtyard_cameras.png) | 565818 | `46a902d1cb96f9cbc02105dff1b76c7699ce89eb03d43166f6cea1bffbba96ab` |
| [courtyard_orbit_25s.mp4](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/courtyard_orbit_25s.mp4) | 33593292 | `ad1363fcb747d7865f9ef7f93d8bc9b0e90cec8d7bc7acc5dc280cfea1a7f1f5` |
| [courtyard_reconstruction.glb](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/courtyard_reconstruction.glb) | 3200924 | `d35c11483f794adfc5703e661e1d472edbc33731d99a31f2b1cdd6e5e18593e2` |
| [courtyard_camera_only.npz](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/courtyard_camera_only.npz) | 3553 | `ec990caeacd6a9cf81f7e29c97e3dfb8cdb2693e1a1d3e716bbcfa36cbaec083` |
| [courtyard_manifest.csv](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/courtyard_manifest.csv) | 5619 | `28a0e0c3986e08845c870d3c91dc3649b1061b706a36dcd18db5d4ef1cabd984` |
| [courtyard_config.json](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/courtyard_config.json) | 13440 | `7ff862199c5fc018bd0b1d414c1387c8f8cd2c6460ffeeaa757bb23d2fdf9d05` |
| [courtyard_display_config.json](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/courtyard_display_config.json) | 263 | `14584835e92231158311901054f6c40af8e14ff900d58a42a16abacb60260aa2` |
| [camera_poses.csv](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/camera_poses.csv) | 14555 | `0e67e577773b041de6f5e8eaad4b12c97f5b66d6eb2ede8f6914f8329d9bf240` |
| [render_metadata.json](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/render_metadata.json) | 1504 | `fea88a6c0a682f81632735c4c0acd888f4005e61788b9afac0eb3b46cc687880` |
| [courtyard_caption_and_claims.md](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/courtyard_caption_and_claims.md) | 1738 | `b0a19381c588fbadaed5976e6ce0d2a296e14e3375b822b0fee678751e434860` |
| [courtyard_render_notes.md](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/courtyard_render_notes.md) | 2171 | `f316dde359154d933284a03b1a7dd1bc02068bf91416972d583a74309a5142df` |
| [courtyard_review.md](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/courtyard_review.md) | 2135 | `c0511267de0e6498ae7b70b54a1321a6098ac4e7fee94a2ff5afaa2cada3ba1d` |

相机轻量文件从04完整 NPZ直接导出，保持38项原顺序、坐标与浮点精度；尺寸518×350来自同次config。外参world→camera，任意尺度。Courtyard 的序号/时间字段不是实测时间轨迹；0…37只表示图片输入次序。原始 GLB 坐标与渲染显示旋转分开，详见 render_metadata。可辨建筑立面，但有缺口、稀疏及漂浮点，不是闭合网格或3DGS。

关键帧 `view_az0.png / view_az90.png / view_az180.png / view_az270.png` 在三号R1包 `Courtyard复验/素材/`，00包 `revisions/v2_20261207/courtyard_media/` 有同源副本。同一批素材已逐项放到本 Release，不必另取便捷取件包。

当前试播：二号 Windows Media Player 实际启动、暂停、拖动到约12.5秒及23.7秒；3D查看器实际打开并旋转GLB。三号记录了QuickTime试播。视频300帧、12fps、25秒。二号原生操作证据在本目录 [本机打开与播放验收_20261208.md](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/NATIVE_PLAYBACK_REVIEW.md) / [NATIVE_OPEN_PLAYBACK_20261208.json](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/NATIVE_OPEN_PLAYBACK_20261208.json)；三号记录在 [courtyard_review.md](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/courtyard_review.md)。最终演示设备仍需四号本人试播。05包历史文档的GUI待完成状态，以这些较新记录为准。

## GitHub 附件与全部分包

以下链接均指向同一个公开 GitHub Release。00–06保持原始字节；三号R1附件改名为08_role3_R1_20261208.zip，内容及内部根目录不变。历史云盘仅作备份。

- [原始00–04](https://github.com/jiaxiangkang387/preforVGGT/releases/tag/handoff-20261208-v2)
- [V2补充05–06](https://github.com/jiaxiangkang387/preforVGGT/releases/tag/handoff-20261208-v2)
- [三号R1](https://github.com/jiaxiangkang387/preforVGGT/releases/tag/handoff-20261208-v2)
- [本目录](https://github.com/jiaxiangkang387/preforVGGT/releases/tag/handoff-20261208-v2)

|实际文件|目录|字节数|SHA-256|
|---|---|---:|---|
| [00_materials_code.zip](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/00_materials_code.zip) | [原始00–04](https://github.com/jiaxiangkang387/preforVGGT/releases/tag/handoff-20261208-v2) | 300566415 | `5b53da49cc051fe142b78ef3125e6ecc31581b515683abb503ce993206cd4dcd` |
| [01_TUM_inputs.zip](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/01_TUM_inputs.zip) | [原始00–04](https://github.com/jiaxiangkang387/preforVGGT/releases/tag/handoff-20261208-v2) | 366933215 | `d1d9829750dde61ff347449b8f9cbdaf3b1b4b619c7b95064e528cf3b9ace237` |
| [02_TUM_runs.zip](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/02_TUM_runs.zip) | [原始00–04](https://github.com/jiaxiangkang387/preforVGGT/releases/tag/handoff-20261208-v2) | 526692078 | `f72c64f8f01da4ecfdbc531010bb9cb77d9f829fc902bc200f35da0b23a97a42` |
| [03_Courtyard_inputs.7z](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/03_Courtyard_inputs.7z) | [原始00–04](https://github.com/jiaxiangkang387/preforVGGT/releases/tag/handoff-20261208-v2) | 500990569 | `9dc3126363bc89b229e2b564c7725f1b858a52b46a5452ccfb9e9eb8e72ba26d` |
| [04_Courtyard_run.zip](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/04_Courtyard_run.zip) | [原始00–04](https://github.com/jiaxiangkang387/preforVGGT/releases/tag/handoff-20261208-v2) | 236165875 | `12c1a35eaef74ee3da3bb36d5bcf12f9287a789d17b059fdd6088850fd3f3f39` |
| [05_handoff_20261208.zip](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/05_handoff_20261208.zip) | [V2补充05–06](https://github.com/jiaxiangkang387/preforVGGT/releases/tag/handoff-20261208-v2) | 19399891 | `88105fc7666114a632506e06dace6f9b80bfeb6e7a09811aa477219e07a02861` |
| [06_TUM40_quick_start.zip](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/06_TUM40_quick_start.zip) | [V2补充05–06](https://github.com/jiaxiangkang387/preforVGGT/releases/tag/handoff-20261208-v2) | 3567957 | `01bd72f9d01881b9f66f3971d15a7810bf60b1b78cee90fddcfb8f2389ab912f` |
| [VGGT_三号真实复核_20261208_R1.zip](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/08_role3_R1_20261208.zip) | [三号R1](https://github.com/jiaxiangkang387/preforVGGT/releases/tag/handoff-20261208-v2) | 182955385 | `717f0a9f607daeb93acb1ca4f8d4649d4babd7af99dc43dfc36876e4d699cb94` |

00/01/02/04/05 合并解到同一根目录；03解到该根 `data/eth3d/` 下；06可单独解压。三号R1自带根目录，下面用 `R1/` 简写该根。所有分包的成员路径、字节数和SHA见本目录 [全部文件定位与校验.csv](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/ALL_FILES_INVENTORY.csv)。00–06冻结文件保持不变。本表各分包SHA已重新计算；R1另逐项核验内部SHA清单。

## 二号原始材料完整定位

### TUM E0 / 10 / 20 / 40

下表每行都包含八项文件：`predictions.npz`、`manifest.csv`、`config.json`、`inference.log`、`performance.csv`、`performance.json`、`reconstruction.glb`、`display_config.json`。本轮逐项检查这些实际成员存在；逐文件大小和SHA在CSV中。

|实验|分包内目录|
|---|---|
| `e0` | `02_TUM_runs.zip → outputs/e0/` |
| `tum_10` | `02_TUM_runs.zip → outputs/tum_10/` |
| `tum_20` | `02_TUM_runs.zip → outputs/tum_20/` |
| `tum_40` | `02_TUM_runs.zip → outputs/tum_40/` |

|其余必交项目|可读副本位置|
|---|---|
|冻结四套清单与协议|00 → `manifests/manifest_e0.csv`、`manifest_10.csv`、`manifest_20.csv`、`manifest_40.csv`、`protocol.json`；`docs/depth_protocol.md`|
|全部原RGB/深度与索引真值|01 → `data/rgbd_dataset_freiburg1_desk/rgb/`、`depth/`、`rgb.txt`、`depth.txt`、`groundtruth.txt`（覆盖冻结清单）|
|原始评价汇总/逐帧/检查数组|00 → `outputs/depth_evaluation/depth_metrics.csv`、`depth_metrics.json`、`per_frame_metrics.csv`、`inspection.npz`|
|原图表与来源|00 → `outputs/figures/`、`archive/`；R1 → `汇报源表与原图/`（figures_metadata、runs、源表、slides_data）|
|实际推理代码|05 → `handoff_20261208/source_at_run/tum_wrapper_11d1ced.tar.gz`、`courtyard_run_vggt.py`、`code_identity.json`|
|运行环境/可复算入口|05 → `scripts/install_environment.sh`、`scripts/run_core.sh`；R1 → `运行日志与脚本/代码快照/environment/inference-lock-140.txt`及`运行日志与脚本/版本.json`|
|二号技术自检|本目录[二号原始包与自检确认.md](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/ROLE2_SELF_CHECK.md)；05的`handoff_20261208/二号发件自检.md`；V2目录的CLOUD_READBACK与CLOUD_ORIGINAL_RUNS_READBACK|

TUM实际wrapper提交11d1ced73a28f25b56877da47f720b1b766fad1c；VGGT官方提交a288dd0f14786c93483e45524328726ab7b1b4ce。Courtyard临时运行目录无git元数据，原config的wrapper_commit=unavailable保留；已归档运行脚本及其SHA，不能把后续GitHub提交冒称运行提交。

### Courtyard 原实验

|必交项目|可读副本位置|
|---|---|
|38张官方去畸变源图|03 → `courtyard/images/dslr_images_undistorted/`；官方来源https://www.eth3d.net/data/courtyard_dslr_undistorted.7z |
|来源/逐图清单|00 → `data/eth3d/courtyard/data_provenance.json`、`image_inventory.csv`|
|实际入模顺序/冻结协议|04 → `outputs/eth3d_courtyard_n38_run01/manifest.csv`；00 → `manifests/input_order.csv`、`manifest_eth3d_courtyard.csv`、`courtyard_protocol.md`|
|同次完整八项运行输出|04 → `outputs/eth3d_courtyard_n38_run01/`，八项名称同TUM表；完整NPZ含相机内外参，轻量导出在本目录|
|渲染源码与日志|00 → `revision_tools/render_courtyard.py`、`revisions/v2_20261207/logs/render_courtyard.log`；图注/参数/视频/关键帧见上方第11页专栏|

## 三号 PR 对应真实复核与定稿

[PR #1](https://github.com/jiaxiangkang387/preforVGGT/pull/1) 当前为 open，head `8e9988a1464438d1a7f894916ab517e4b2b25092`，base `afc965f20fab8a687cd8a8467995d77937db74ff`。三号R1打包时本地提交4bffccdf065904822ad339116e015f9e4327ca61；本轮比较R1代码快照与PR各改动文件的Git blob SHA，运行代码及结果小表相同，详见FINAL_LOCAL_VERIFICATION.json。只记录和定位此次复核，不改变PR状态。

|要求|三号R1实际输出目录/文件|
|---|---|
|原协议重新复算|`原协议复算/`：depth_metrics.csv/json、per_frame_metrics.csv、inspection.npz|
|三个采样分支|`真实采样对照/{legacy_opencv_nearest,opencv_nearest_exact,pil_nearest}/`，每分支同上四文件，包含10/20/40档；根alignment_sensitivity.json|
|原生支持域与固定共同像素|`困难帧与共同像素/sensitivity_all.csv`（18行）、sensitivity_per_frame.csv（126行）、fixed_support.npz、review_summary.json|
|独立实现/发布表/逐帧对照|`复核记录/发布表逐项对照/`、original_vs_recomputed.csv、per_frame_original_vs_recomputed.csv、per_frame_comparison.json|
|报告、命令、日志、环境|[TUM真实复核说明.md](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/TUM_depth_review.md)、`运行日志与脚本/复算命令.md`、版本.json、代码快照；`复核记录/alignment.log`、independent.log、table_audit.log、tests.log等|
|40帧轻量vs完整及时间关联|`TUM40轨迹输入/trajectory_input_check.json`、association_40.csv；[TUM40轨迹输入复验.md](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/TUM40_trajectory_review.md)；本目录另核对了二号/三号轻量数组一致|
|Courtyard复验与试播|`Courtyard复验/courtyard_review.md`；`复核记录/handoff_verification.json`、contracts.json；本目录有同报告副本|
|发件/收件自检|本目录[三号收件验收.md](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/ROLE3_RECEIPT_REVIEW.md)、[三号发件自检.md](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/ROLE3_SELF_CHECK.md)（R1逐字节副本）；本人签收仍见R1 `签收记录_待本人确认.md`|

### 两个指定困难帧

帧号严格为 `1305031464.695663` 和 `1305031465.695668`。R1 `困难帧与共同像素/hard_frame_<帧号>.png` 含参考深度、20/40预测、误差与局部放大；对应 `hard_frame_<帧号>/` 含 rgb.png、mask.png、arrays.npz、metadata.json（GT源文件、ROI、颜色范围、尺度与图注边界）。数组含gt_depth_m、pred20_m、pred40_m、mask、rgb；误差可核对为abs(predN_m-gt_depth_m)，仅在mask上评价。20/40使用各自标定的单一尺度，不能用逐帧诊断尺度替代正式分数。

### 第5–9页采用与第12页结论

本目录可单独下载 [Part2_3_v2.0_三号采用版.pptx](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/Part2_3_v2.0_adopted.pptx) 与 [Speech_2_3_v2.1_三号采用版.txt](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/Speech_2_3_v2.1_adopted.txt)，均直接从R1取出。PPT与二号v2.0逐字节一致，二号已在WPS检查五页及可编辑图表；三号逐页对数，讲稿v2.1修正覆盖率为70.17%并更新试播状态。采用说明与逐页对数、结论与变更记录亦单独提供。图表源文件/引用留在R1 `汇报源表与原图/`、`逐帧及尺度诊断/`、PPT备注及00原稿中。

第12页可用：TUM固定片段20→40帧，forward约2.41倍，RMSE仅降约0.30mm、AbsRel反升；20帧只是该片段折中候选，不能称通用最优。正式结果沿用冻结普通OpenCV最近邻，不挑更低采样分数。真实ATE、第10–12页合版、最终设备彩排由四号继续；本交接不宣称全组已完成。

## 自检与后续确认

本轮已核对原包定位、八项运行产物、三号真实包SHA/CRC/内部清单、PR代码对应关系、轻量相机精确一致性。历史云盘回读见 [FINAL_CLOUD_READBACK.json](https://github.com/jiaxiangkang387/preforVGGT/releases/download/handoff-20261208-v2/FINAL_CLOUD_READBACK.json)。本次GitHub附件清单及校验见 `RELEASE_ASSETS.json`、`SHA256SUMS.txt`。接收人本人签收未代填；可直接转发本Release链接。
