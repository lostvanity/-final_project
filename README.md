# -final_project
用纯 NumPy 复现微调后的 OpenCLIP ViT-B-32：图像塔与文本塔各输出 512 维单位向量，
再计算余弦相似度、对称 CLIP 损失，并在 10 个精选案例上做文搜图 / 图搜文检索。
原九组 TODO 共 45 处空位全部按 Step 说明填写，保留原有 TODO 编号、注释与尺寸约定。

## 环境要求

- Python 3.9 或更新版本（开发时使用 3.13）
- NumPy >= 1.24
- Pillow >= 10

无需 GPU，运行过程完全离线。

## 文件结构

- `image_encoder.py`：图像塔，TODO-01 ~ TODO-06
- `text_encoder.py`：文本塔，TODO-07
- `clip.py`：相似度、对称损失、检索入口，TODO-08 ~ TODO-09
- `preprocess_image.py` / `preprocess_text.py`：给定的图像与 BPE 文本预处理（未修改）
- `helpers.py`：给定的数值辅助代码（未修改）
- `test.py`：检查与检索命令行入口（未修改）
- `openclip.npz`：完整 OpenCLIP 权重与 BPE merges（约 613 MB）
- `demo_data/`：10 个演示案例的图片、`cases.json`、教师 FP32 参考特征 `reference.npz`
- `requirements.txt`：依赖清单

## 安装与准备

```bash
python -m pip install -r requirements.txt
```
## 复现步骤
1. 完整检查（数值参考 + 十案例检索）
```bash
python -B test.py --check
```
预期输出包含：

plaintext

PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2922595728106223e-05
T2I-01 PASS ... （共 5 条文搜图）
I2T-01 PASS ... （共 5 条图搜文）
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
-B 用于禁止生成 __pycache__，保持仓库干净。

2. 文搜图
```bash

python -B test.py --text "a person riding a bicycle"
```
输出为最佳匹配图片路径。

3. 图搜文
```bash

python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
```
输出为最佳 caption 和 headline。

4. 交互模式
```bash

python -B test.py --interactive
```
直接输入文字或粘贴图片路径，输入 q 退出。

5. 导出结果
```bash

python -B test.py --text "a basketball player" --output results
```
图片、caption/headline 和 results.json 保存到 results/text/。


## 数据与范围说明
根目录 data.csv 保留 20,000 条原始记录；本包只附 10 个演示案例的图片与特征
十案例用于代码正确性核对，不代表完整数据集准确率
运行时不联网
