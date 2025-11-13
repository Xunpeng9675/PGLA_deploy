import onnxruntime as ort
import numpy as np
import cv2
from PIL import Image


def debug_model():
    # 加载模型
    model_path = "models/pgla_fusion_model.onnx"
    session = ort.InferenceSession(model_path)

    print("=== 模型信息 ===")
    print("输入信息:")
    for input_info in session.get_inputs():
        print(f"  {input_info.name}: {input_info.type} {input_info.shape}")

    print("输出信息:")
    for output_info in session.get_outputs():
        print(f"  {output_info.name}: {input_info.type} {input_info.shape}")

    # 创建有意义的测试输入（不是全0或全1）
    dummy_visible = np.random.rand(1, 1, 128, 128).astype(np.float32) * 0.5 + 0.3  # [0.3, 0.8]
    dummy_infrared = np.random.rand(1, 1, 128, 128).astype(np.float32) * 0.5 + 0.2  # [0.2, 0.7]

    print(f"\n=== 测试输入 ===")
    print(f"可见光输入范围: [{dummy_visible.min():.3f}, {dummy_visible.max():.3f}]")
    print(f"红外输入范围: [{dummy_infrared.min():.3f}, {dummy_infrared.max():.3f}]")

    # 推理
    outputs = session.run(
        None,
        {
            'visible_image': dummy_visible,
            'infrared_image': dummy_infrared
        }
    )

    print(f"\n=== 模型输出 ===")
    print(f"输出形状: {outputs[0].shape}")
    print(f"输出范围: [{outputs[0].min():.6f}, {outputs[0].max():.6f}]")
    print(f"输出均值: {outputs[0].mean():.6f}")

    # 检查输出是否全0
    if np.all(outputs[0] == 0):
        print("❌ 警告: 输出全为0!")
    else:
        print("✅ 输出正常")


if __name__ == "__main__":
    debug_model()