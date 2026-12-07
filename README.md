# SFG-3DGS：基于空频双域结构先验引导的三维高斯辐射场重建方法

> 官方代码库｜《计算机应用研究》

本仓库提供SFG-3DGS完整模型的训练、深度先验生成与评价代码。方法融合空频结构先验、自适应致密化、硬截断单目深度约束和尺度感知球谐正则化。

![SFG-3DGS总体架构](assets/method_overview.png)

*图1　SFG-3DGS算法总体架构。*

## 环境配置

项目配置以实际运行环境为基础：Python 3.10.14、PyTorch 2.2.2和CUDA 11.8。

克隆仓库并获取子模块：

```bash
git clone --recursive https://github.com/wtwtwt-hue/SFG-3DGS.git
cd SFG-3DGS
conda env create --file environment.yml
conda activate sfg-3dgs
pip install -r requirements-depth.txt
```

CUDA扩展的编译需要可用的C++编译器、CUDA开发工具及与PyTorch匹配的运行环境。`requirements-depth.txt`用于补充Depth Anything V2的Hugging Face推理依赖。

## 数据集准备与完整模型运行

本文使用Mip-NeRF360和Tanks and Temples数据集。请从相应官方渠道获取数据，默认目录结构为：

```text
data/
├── mipnerf/
│  
└── tandt_db/tandt/
    ├── truck/
    └── train/
```

每个场景目录应包含原始图像、COLMAP位姿与稀疏点云。生成深度后，同名的`.npy`文件默认保存在该场景的`depths/`目录中。

**以下命令均以Mip-NeRF360数据集的Bonsai场景为例，并假设已在仓库根目录下执行。**使用其他场景时，将场景路径或场景名称替换为实际名称即可。

### 步骤1：生成单目深度先验

以下命令读取`data/mipnerf/bonsai/images/`中的图像，并将深度先验保存到`data/mipnerf/bonsai/depths/`：

```bash
python generate_depth.py \
  --scene_path data/mipnerf/bonsai
```

使用模型为`depth-anything/Depth-Anything-V2-Base-hf`，首次运行会自动下载权重。例如，处理Bicycle场景时，将`--scene_path`改为`data/mipnerf/bicycle`；处理Truck场景时，则改为`data/tandt_db/tandt/truck`。

### 步骤2：训练完整模型

以下命令同样以Bonsai场景为例：

```bash
bash scripts/train_full.sh bonsai 0
```

第一个参数`bonsai`为场景名称，第二个参数`0`为GPU编号。脚本会启用SFG-3DGS完整模型，训练30000次迭代，结果默认保存至`output/full/bonsai`。Bonsai属于Mip-NeRF360室内场景，脚本会自动添加`-r 2`；室外场景自动添加`-r 4`，Truck与Train不额外降采样。

### 步骤3：渲染并计算指标

继续使用上面Bonsai场景的数据目录和训练输出目录，并传入与训练一致的分辨率参数`-r 2`：

```bash
bash scripts/evaluate.sh \
  data/mipnerf/bonsai \
  output/full/bonsai \
  -r 2
```

该命令先渲染测试视角，再计算PSNR、SSIM和LPIPS。评价Mip-NeRF360其他室内场景时同样添加`-r 2`，室外场景添加`-r 4`；Truck与Train无需额外添加分辨率参数。

## 定性对比

下图对应论文图4对比效果。上组为室外Bicycle场景，下组为室内Bonsai场景；每组从左到右依次为真实图像、SFG-3DGS重建结果和原生3DGS重建结果。彩色观察框标出的区域在各视图下方放大显示，便于比较车轮辐条、远景植被、盆栽细节与墙面区域的重建差异。

![SFG-3DGS与3DGS的定性对比](assets/qualitative_comparison.jpg)

*图2　SFG-3DGS与原生3DGS在Bicycle和Bonsai场景上的新视角合成定性对比。*

## 许可证与致谢

本项目基于3D Gaussian Splatting开发，原始代码及衍生工作遵循仓库中的[Gaussian-Splatting License](LICENSE.md)，仅限非商业研究和评估使用。第三方组件遵循各自许可证。

感谢以下项目及其作者：

- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)
