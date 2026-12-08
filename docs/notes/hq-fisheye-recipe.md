# 高质量重建版（HQ）：鱼眼原图训练

v2 快速结构版在去畸变图上训练，HQ 在鱼眼原图上训练。两者共用同一份位姿。
本文记录 HQ 的固定配置与实测依据。

## 为什么位姿可以直接复用

`compute_undistort_map.py` 的 `initUndistortRectifyMap` 传的是 `R = np.eye(3)`：

```python
map1, map2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), K_new, new_size, cv2.CV_16SC2)
```

`R = eye(3)` 表示去畸变前后光心与朝向完全相同，只换"3D 方向 → 像素"的采样函数。
v66 解出的每帧 `(R, t)` 在鱼眼坐标系里同样成立，一字不改。

实测（legacy 模型真实 2D 观测反查，1355 帧中的 5 帧）：

| 帧 | 观测数 | 针孔重投影中位误差 | 鱼眼解析投影 vs 去畸变表 |
|---|---|---|---|
| 1765819880702943090 | 1933 | 0.679 px | 0.768 px |
| 1765819889189544658 | 1265 | 1.003 px | 0.934 px |
| 1765819883703974260 | 1817 | 0.714 px | 0.800 px |

两种口径残差同量级（都在 1 px 内），说明位姿在两套相机模型下自洽。

## 相机模型

spirula 的 `ColmapParser.cpp` 认 `OPENCV_FISHEYE`，映射到 `FISHEYE + ThinPrism(k1..k4)`：

```cpp
} else if (cam.model == "OPENCV_FISHEYE") {
    need(8);
    o.fx = P(0); o.fy = P(1); o.cx = P(2); o.cy = P(3);
    o.model = CameraModelType::FISHEYE;
    o.distortion = CameraDistortionType::ThinPrism;
    o.dist[0] = P(4); o.dist[1] = P(5); o.dist[2] = P(6); o.dist[3] = P(7);
}
```

光栅化走 `warp.slang` 的 `fisheye_proj`，并有 4 个 parity 测试覆盖
（`split_faces_test.cpp`、`footprint_exact.cpp`、`raster_bwd_parity.cpp`、`warp_parity.cpp`）。

**不要把鱼眼原图配 `PINHOLE` 内参**：投影公式不同，训练会收敛到错的结构。

## cameras.txt

来自 `calibration.json`（2912×2912，`OPENCV_FISHEYE`）：

```
1 OPENCV_FISHEYE 2912 2912 785.6572060906 785.9985572138 1448.8664309521 1449.2693588251 0.082130523279 -0.011824228308 -0.003422519606 0.000104384539
2 OPENCV_FISHEYE 2912 2912 789.9702251775 789.8968514578 1453.5990902854 1448.8836956568 0.082804462461 -0.013452180353 -0.002037580327 -0.000291700103
```

## 目录结构

```
<dataset>/
  sparse/0/
    cameras.txt      # 上面这份
    images.txt       # v66 输出，位姿一字不改
    points3D.txt     # 必须有 txt：ColmapParser 只读 points3D.bin/.txt，不读 .ply
  images/
    left/<stem>.jpg  # 软链到鱼眼原图
    right/<stem>.jpg
  masks/             # 2912 原生 mask（B 路线：鱼眼域上算）
    left/<stem>.png
    right/<stem>.png
```

`points3D.txt` 容易漏：v66 的 `prune_pose_intermediates` 保留了 `points3D.txt`，
但 `sparse_gs` 里同时有 `.ply` 和 `.txt`，只拷 `.ply` 会让 spirula 报
"数据集没有初始点云"。用 `.ply` 时必须 `--random-init never`，否则会被随机初始化覆盖。

## 两个版本的差异

| | v2 快速结构版 | HQ 高质量重建版 |
|---|---|---|
| 训练图像 | 去畸变 1600×1600 | 鱼眼原图 2912×2912 |
| 相机模型 | `PINHOLE 1600 1600 800 800 800 800` | `OPENCV_FISHEYE 2912 2912 ...` |
| mask 域 | 去畸变域 1600 | 鱼眼原生域 2912 |
| 位姿 | v66 输出 | 同一份 |
| 视场 | 半角 55° | 半角 101.5° |

去畸变图只覆盖鱼眼半径 `r/H <= 0.548`（场角 55°）。统计 327,079 个 3D 点的场角分布：

```
  0- 20 deg :  29.60%
 20- 35 deg :  25.52%
 35- 50 deg :  17.22%
 50- 65 deg :  10.83%     <- 55° 分界
 65- 85 deg :  13.22%
 85-110 deg :   3.61%

场角 <55°（v2 可见）: 76.5%
场角 ≥55°（只有 HQ）: 23.5%
```

HQ 多覆盖 23.5% 的 3D 点，这是"高质量"的实际来源。

## 黑角

鱼眼圆盘占整帧 `pi*H^2/(2H)^2 = 78.5%`，四角 21.5% 是纯黑无反光。
这部分要遮掉，否则训练把黑色当真实颜色，在角落生成暗高斯。
`border_enable`（预设里的 `detect_border`）会自动检测镜头圆边界。

## 实测

3000 步，271 个验证视角，同一份位姿与点云：

| 组 | 相机模型 | 图像 | PSNR mean | PSNR median |
|---|---|---|---|---|
| HQ | `OPENCV_FISHEYE` | 鱼眼 2912 | 18.47 | 18.50 |
| v2 口径 | `PINHOLE` | 去畸变 1600 | 20.65 | 20.53 |

**HQ 的 PSNR 更低是预期内的**，不是配错了：

- 2912² 是 1600² 的 3.3 倍像素，同样 3000 步，HQ 每像素得到的优化量少 3.3 倍
- HQ 多出的 23.5% 场角是边缘区，鱼眼边缘本身被拉伸、分辨率最低
- 去畸变图经过插值，自带平滑，等于免费拿到低通滤波后的目标

PSNR 不是 HQ 的目标；HQ 的目标是覆盖 v2 看不到的视场和保留原生细节。
判断配置对不对要看结构是否自洽，而不是比 PSNR。

### 结构验证

渲染图能还原**圆形视野**：这是针孔投影不可能产生的形状。

| 帧 | GT 圆半径 | 渲染圆半径 | 半径差 |
|---|---|---|---|
| 00000 | 1560.2 px | 1557.6 px | 2.6 px |
| 00001 | 1566.0 px | 1557.6 px | 8.4 px |
| 00002 | 1562.0 px | 1560.2 px | 1.8 px |

反向对照（同一批鱼眼原图，但 `cameras.txt` 写成 `PINHOLE`）：300 步时
PSNR 11.91 dB vs 正确配置 13.81 dB，且渲染画面结构错乱、没有干净的圆形边界。

## lidar 播种与相机模型无关

`data/LidarSeed.cpp` 的 `fuse()` 不从图像取色：每个激光点找最近的 COLMAP 点，
有则抄它的 RGB，没有则填灰 128。全程没有相机、投影或像素坐标的参与。

所以 v2 与 HQ 可以用同一份 `--lidar-seed` 和同一个 `--lidar-seed-voxel 0.05`，
不必因为换了相机模型而改。这与 v66 的 `prepare_lidar_floor_init.py --cameras`
不同——那份会按投影取色，spirula 这份不会。

## 一处会静默出错的地方

mask 尺寸必须与训练图一致。`find_aux_file` 只按文件名找，不校验尺寸，
把 1600 的 mask 配 2912 的图会训练出一个全错的遮盖，而不是报错。
