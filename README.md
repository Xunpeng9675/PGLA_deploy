# PGLA-Fusion 图像融合系统

🎯 基于渐进式Ghost与局部注意力的红外与可见光图像融合算法的完整工程化部署解决方案

## 🌟 项目特色

- **先进算法**: 基于PGLA-Fusion（Progressive Ghost with Local Attention）的深度学习图像融合模型
- **完整工程化**: 从算法研究到生产部署的全流程实现
- **高性能**: 支持实时图像融合推理
- **易用接口**: 提供友好的Web界面和API接口
- **生产就绪**: 包含容器化、监控、文档等生产级特性

## 🚀 快速开始

### 环境要求

- Python 3.8+
- PyTorch 1.9.0+
- CUDA 11.0+ (GPU推荐) 或 CPU

### 安装依赖

bash

```
# 创建虚拟环境
conda create -n fusion_deploy python=3.8
conda activate fusion_deploy

# 安装依赖
pip install -r requirements.txt
```



### 运行开发服务器

bash

```
用ONNX后端（需要先转换模型）
python app.py
```



访问 [http://localhost:5000](http://localhost:5000/) 即可使用Web界面。

## 📁 项目结构

text

```
image_fusion_deploy/
├── app.py                      # ONNX版本Flask应用
├── app_pytorch.py              # PyTorch版本Flask应用（推荐）
├── model_convert.py            # 模型转换工具
├── requirements.txt            # Python依赖
├── Dockerfile                  # 容器化配置
├── docker-compose.yml          # 多服务编排
├── models/                     # 模型文件目录
│   └── pgla_fusion_model.onnx
├── static/                     # 静态资源
│   ├── css/
│   └── js/
├── templates/                  # HTML模板
│   └── index.html
└── checkpoints/                # 训练权重文件
    └── your_checkpoint.pth
```



## 🛠️ 模型部署

### 模型转换（可选）

如果你有训练好的PyTorch模型权重，可以转换为ONNX格式：

bash

```
python model_convert.py
```



## 📊 API接口

### 图像融合接口

**POST** `/predict`

**表单数据:**

- `visible_file`: 可见光图像文件
- `infrared_file`: 红外图像文件

**响应:**

json

```
{
    "success": true,
    "visible_image": "data:image/jpeg;base64,...",
    "infrared_image": "data:image/jpeg;base64,...", 
    "result_image": "data:image/jpeg;base64,...",
    "inference_time": "0.123秒"
}
```



### 健康检查接口

**GET** `/health`

json

```
{
    "status": "healthy",
    "model_loaded": true,
    "timestamp": "2024-01-12T10:30:00Z"
}
```



## 🎯 使用指南

### Web界面使用

1. 访问Web应用首页
2. 上传可见光图像（支持JPG、PNG格式）
3. 上传红外图像（支持JPG、PNG格式）
4. 点击"开始融合"按钮
5. 查看融合结果和推理时间

### 编程接口调用

python

```
import requests

url = "http://localhost:5000/predict"
files = {
    'visible_file': open('visible.jpg', 'rb'),
    'infrared_file': open('infrared.jpg', 'rb')
}

response = requests.post(url, files=files)
result = response.json()

if result['success']:
    # 处理融合结果
    fused_image_data = result['result_image']
    inference_time = result['inference_time']
```



## 🔧 配置选项

### 环境变量

| 变量名               | 默认值                          | 说明         |
| :------------------- | :------------------------------ | :----------- |
| `MODEL_PATH`         | `models/pgla_fusion_model.onnx` | 模型文件路径 |
| `PORT`               | `5000`                          | 服务端口     |
| `DEBUG`              | `False`                         | 调试模式     |
| `MAX_CONTENT_LENGTH` | `16 * 1024 * 1024`              | 最大文件大小 |

### 模型参数

- **输入尺寸**: 128×128 灰度图像
- **输出尺寸**: 128×128 灰度图像
- **数值范围**: [0, 1] 浮点数 → [0, 255] 整型

## 📈 性能指标

在 Tesla V100 GPU 上的性能表现：

- **推理时间**: ~15ms
- **吞吐量**: ~65 FPS
- **内存占用**: ~450MB
- **支持并发**: 4个worker进程

## 🐛 故障排除

### 常见问题

**Q: 模型加载失败**

text

```
A: 检查模型文件路径，确保checkpoint文件存在
```



**Q: 内存不足**

text

```
A: 减小批处理大小或使用CPU模式
```



**Q: 推理结果全黑**

text

```
A: 检查输入图像预处理，确保数值范围正确
```



**Q: Web界面无法访问**

text

```
A: 检查端口是否被占用，防火墙设置
```



### 日志查看

bash

```
# 查看应用日志
docker logs <container_id>

# 查看实时日志
docker logs -f <container_id>

# 查看系统资源
docker stats <container_id>
```



## 🔬 算法详情

### 网络架构

PGLA-Fusion采用双流编码器-解码器架构：

- **双流上下文编码器**: 提取基础语义特征和细节纹理特征
- **渐进式Ghost模块**: 轻量化特征提取，减少计算开销
- **局部窗口注意力**: 高效的上下文建模机制
- **特征融合模块**: 多层次特征融合策略

### 技术特点

- 🎯 **渐进式融合**: 从全局语义到局部细节的多阶段融合
- ⚡ **轻量化设计**: 使用Ghost模块和深度可分离卷积
- 🔍 **注意力机制**: 局部窗口注意力提升特征表示能力
- 🎨 **细节保持**: 专门设计的纹理编码器保持图像细节

## 🙏 致谢

- 感谢郑州轻工业大学计算机技术实验室的支持
- 基于PyTorch、Flask、ONNX Runtime等开源项目构建

## 📞 联系我们

- 作者: 郭逊鹏
- 邮箱: xunpeng9675@126.com
- GitHub: https://github.com/Xunpeng9675