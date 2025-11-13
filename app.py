from flask import Flask, request, jsonify, render_template
import onnxruntime as ort
import numpy as np
from PIL import Image
import io
import cv2
import os
import base64
import time

app = Flask(__name__)
# 创建必要的目录
os.makedirs('uploads', exist_ok=True)
os.makedirs('models', exist_ok=True)

# 加载ONNX模型
model_path = "models/pgla_fusion_working.onnx"
try:
    session = ort.InferenceSession(model_path)
    print("PGLA-Fusion模型加载成功!")
except Exception as e:
    print(f"模型加载失败: {e}")
    session = None


def preprocess_single_image(image, target_size=128):
    """改进的预处理函数"""
    # 转换为numpy数组（保持原始色彩）
    img = np.array(image)

    # 如果是RGB图像，转换为灰度（模型需要单通道输入）
    if len(img.shape) == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    elif len(img.shape) == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)

    # 确保是float32类型
    img = img.astype(np.float32)

    # Resize到模型需要的尺寸
    img = cv2.resize(img, (target_size, target_size))

    # 归一化 [0,255] -> [0,1]
    img = img / 255.0

    # 添加通道和batch维度 [H,W] -> [1,1,H,W]
    img = np.expand_dims(img, axis=0)
    img = np.expand_dims(img, axis=0)

    return img


def preprocess_image_pair(visible_img, infrared_img):
    """预处理图像对"""
    visible_processed = preprocess_single_image(visible_img)
    infrared_processed = preprocess_single_image(infrared_img)
    return visible_processed, infrared_processed


def postprocess_output(output):
    """改进的后处理函数"""
    # 输出形状: [1, 1, H, W]
    output = output[0, 0]  # 移除batch和channel维度 -> [H, W]

    # 检查输出范围
    print(f"输出值范围: [{output.min():.6f}, {output.max():.6f}]")

    # 如果输出范围异常，进行修正
    if output.max() <= 1.0 and output.min() >= 0:
        # 输出已经在[0,1]范围内，直接转换
        output = (output * 255.0).clip(0, 255).astype(np.uint8)
    else:
        # 输出可能在其他范围，进行归一化
        output_normalized = (output - output.min()) / (output.max() - output.min() + 1e-8)
        output = (output_normalized * 255.0).clip(0, 255).astype(np.uint8)

    print(f"后处理后范围: [{output.min()}, {output.max()}]")
    return output


def keep_original_for_display(image, display_size=256):
    """保持原始图像用于显示（不转灰度）"""
    img = np.array(image)

    # 如果是RGBA，转换为RGB
    if len(img.shape) == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)

    # Resize到显示尺寸
    img = cv2.resize(img, (display_size, display_size))
    return img


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if session is None:
        return jsonify({'error': '模型未加载'})

    # 检查是否上传了两个文件
    if 'visible_file' not in request.files or 'infrared_file' not in request.files:
        return jsonify({'error': '请同时上传可见光图像和红外图像'})

    visible_file = request.files['visible_file']
    infrared_file = request.files['infrared_file']

    if visible_file.filename == '' or infrared_file.filename == '':
        return jsonify({'error': '请选择两个文件'})

    try:
        # 读取图像
        visible_image = Image.open(io.BytesIO(visible_file.read()))
        infrared_image = Image.open(io.BytesIO(infrared_file.read()))

        # 保存原始图像用于显示
        visible_display = keep_original_for_display(visible_image)
        infrared_display = keep_original_for_display(infrared_image)

        # 预处理（用于模型推理）
        visible_processed, infrared_processed = preprocess_image_pair(visible_image, infrared_image)

        print(
            f"可见光输入形状: {visible_processed.shape}, 范围: [{visible_processed.min():.3f}, {visible_processed.max():.3f}]")
        print(
            f"红外输入形状: {infrared_processed.shape}, 范围: [{infrared_processed.min():.3f}, {infrared_processed.max():.3f}]")

        # 模型推理
        start_time = time.time()
        outputs = session.run(
            None,
            {
                'visible_image': visible_processed,
                'infrared_image': infrared_processed
            }
        )
        inference_time = time.time() - start_time

        # 后处理
        result_image = postprocess_output(outputs[0])

        # 转换为base64用于前端显示
        _, visible_buffer = cv2.imencode('.jpg', visible_display)
        _, infrared_buffer = cv2.imencode('.jpg', infrared_display)
        _, result_buffer = cv2.imencode('.jpg', result_image)

        visible_base64 = base64.b64encode(visible_buffer).decode('utf-8')
        infrared_base64 = base64.b64encode(infrared_buffer).decode('utf-8')
        result_base64 = base64.b64encode(result_buffer).decode('utf-8')

        return jsonify({
            'success': True,
            'visible_image': f"data:image/jpeg;base64,{visible_base64}",
            'infrared_image': f"data:image/jpeg;base64,{infrared_base64}",
            'result_image': f"data:image/jpeg;base64,{result_base64}",
            'inference_time': f"{inference_time:.3f}秒",
            'debug_info': {
                'output_range': f"[{outputs[0].min():.6f}, {outputs[0].max():.6f}]"
            }
        })

    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"处理失败: {error_details}")
        return jsonify({'error': f'处理失败: {str(e)}'})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)