import torch
import torch.nn as nn
import onnxruntime as ort
import sys
import os
from collections import OrderedDict
import numpy as np

sys.path.append('./model')


def remove_module_prefix(state_dict):
    """移除state_dict中所有的'module.'前缀"""
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    return new_state_dict


def create_exact_training_model():
    """创建与训练时完全一致的模型结构"""
    from PGLA_Fusion import (
        DualStreamContextEncoder,
        DualStreamContextDecoder,
        SemanticFeatureEncoder,
        ProgressiveTextureEncoder,
    )

    # 创建与训练时完全相同的模型
    Encoder = DualStreamContextEncoder(inp_channels=1, out_channels=1, dim=64)
    Decoder = DualStreamContextDecoder(inp_channels=1, out_channels=1, dim=64)
    BaseFuseLayer = SemanticFeatureEncoder(dim=64, num_heads=8)
    DetailFuseLayer = ProgressiveTextureEncoder(num_layers=1, dim=64)

    class PGLAFusionModel(nn.Module):
        def __init__(self, encoder, decoder, base_fuse, detail_fuse):
            super(PGLAFusionModel, self).__init__()
            self.encoder = encoder
            self.decoder = decoder
            self.base_fuse = base_fuse
            self.detail_fuse = detail_fuse

        def forward(self, img_VI, img_IR):
            # 编码
            feature_V_B, feature_V_D, _ = self.encoder(img_VI)
            feature_I_B, feature_I_D, _ = self.encoder(img_IR)

            # 融合
            feature_F_B = self.base_fuse(feature_I_B + feature_V_B)
            feature_F_D = self.detail_fuse(feature_I_D + feature_V_D)

            # 解码
            data_Fuse, _ = self.decoder(img_VI, feature_F_B, feature_F_D)
            return data_Fuse

    return PGLAFusionModel(Encoder, Decoder, BaseFuseLayer, DetailFuseLayer)


def debug_checkpoint_structure():
    """详细分析checkpoint结构"""
    checkpoint_path = "7修改训练文件mkmmd_batch4_epoch5_WIN11_cuda1_v2_4.pth"
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    print("=== Checkpoint结构分析 ===")
    for key in checkpoint.keys():
        if hasattr(checkpoint[key], 'keys'):
            print(f"\n{key} 的键数量: {len(checkpoint[key].keys())}")
            # 打印前5个键名
            keys = list(checkpoint[key].keys())[:5]
            print(f"  示例键: {keys}")

            # 检查是否有module前缀
            has_module = any(k.startswith('module.') for k in checkpoint[key].keys())
            print(f"  包含module前缀: {has_module}")


def load_model_carefully():
    """小心加载模型，确保结构匹配"""
    model = create_exact_training_model()
    checkpoint_path = "7修改训练文件mkmmd_batch4_epoch5_WIN11_cuda1_v2_4.pth"
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    print("\n=== 加载权重 ===")

    # 分别加载每个组件
    components = {
        'encoder': (model.encoder, checkpoint['Encoder']),
        'decoder': (model.decoder, checkpoint['Decoder']),
        'base_fuse': (model.base_fuse, checkpoint['BaseFuseLayer']),
        'detail_fuse': (model.detail_fuse, checkpoint['DetailFuseLayer'])
    }

    for name, (component, state_dict) in components.items():
        print(f"\n加载 {name}...")
        clean_state_dict = remove_module_prefix(state_dict)

        try:
            # 尝试严格匹配
            component.load_state_dict(clean_state_dict)
            print(f"  ✅ {name} 严格加载成功")
        except Exception as e:
            print(f"  ⚠️ {name} 严格加载失败: {e}")
            print(f"  尝试宽松加载...")

            # 获取当前模型的状态字典
            current_sd = component.state_dict()
            print(f"  当前模型键数: {len(current_sd)}")
            print(f"  Checkpoint键数: {len(clean_state_dict)}")

            # 找出匹配的键
            matched_keys = []
            missing_keys = []
            for k in current_sd.keys():
                if k in clean_state_dict:
                    matched_keys.append(k)
                else:
                    missing_keys.append(k)

            print(f"  匹配的键: {len(matched_keys)}")
            print(f"  缺失的键: {len(missing_keys)}")
            if missing_keys:
                print(f"  缺失键示例: {missing_keys[:3]}")

            # 只加载匹配的权重
            for k in matched_keys:
                if current_sd[k].shape == clean_state_dict[k].shape:
                    current_sd[k] = clean_state_dict[k]
                else:
                    print(f"  形状不匹配: {k} - 当前: {current_sd[k].shape}, 检查点: {clean_state_dict[k].shape}")

            component.load_state_dict(current_sd, strict=False)
            print(f"  ✅ {name} 宽松加载完成")

    return model


def test_pytorch_model():
    """测试PyTorch模型"""
    print("\n=== 测试PyTorch模型 ===")
    model = load_model_carefully()
    model.eval()

    # 创建有意义的测试输入
    with torch.no_grad():
        # 使用更真实的输入（类似训练数据）
        dummy_VI = torch.rand(1, 1, 128, 128) * 0.8 + 0.1  # [0.1, 0.9]
        dummy_IR = torch.rand(1, 1, 128, 128) * 0.8 + 0.1  # [0.1, 0.9]

        print(f"测试输入范围:")
        print(f"  可见光: [{dummy_VI.min():.3f}, {dummy_VI.max():.3f}]")
        print(f"  红外: [{dummy_IR.min():.3f}, {dummy_IR.max():.3f}]")

        # 前向传播
        output = model(dummy_VI, dummy_IR)

        print(f"模型输出:")
        print(f"  范围: [{output.min():.6f}, {output.max():.6f}]")
        print(f"  均值: {output.mean():.6f}")
        print(f"  标准差: {output.std():.6f}")

        if torch.all(output == 0):
            print("❌ 模型输出全为0!")
            return False, model
        else:
            print("✅ 模型输出正常!")
            return True, model


def export_working_model(model):
    import os
    import torch
    import onnx
    import onnxruntime as ort
    import numpy as np

    print("\n=== 导出ONNX模型（修正版） ===")
    os.makedirs("models", exist_ok=True)
    onnx_path = "models/pgla_fusion_working.onnx"

    # 固定尺寸 dummy 输入（先用固定尺寸确认导出正确）
    dummy_VI = torch.randn(1, 1, 128, 128)
    dummy_IR = torch.randn(1, 1, 128, 128)

    model.eval()
    model.to('cpu')
    torch.set_grad_enabled(False)

    # 尝试禁用 torch._dynamo（如果存在）
    try:
        import torch._dynamo as dynamo
        if dynamo.is_enabled():
            print("检测到 torch._dynamo 已启用，尝试临时禁用以避免导出冲突。")
            dynamo.disable()
    except Exception:
        pass

    try:
        torch.onnx.export(
            model,
            (dummy_VI, dummy_IR),
            onnx_path,
            export_params=True,
            opset_version=18,               # 使用较新的 opset
            input_names=['visible_image', 'infrared_image'],
            output_names=['fused_image'],
            do_constant_folding=True,
            verbose=True,                   # 开启导出详细日志
            # 注：去掉 dynamic_axes 与非兼容参数，先导出固定输入版确认正确性
        )
    except Exception as e:
        print("⚠️ 导出过程中发生异常：", e)
        raise

    print(f"模型导出到: {onnx_path}")

    # 使用 onnx.checker 校验模型规范性
    try:
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX checker: 模型语法检查通过。")
    except Exception as e:
        print("⚠️ ONNX checker 检查失败：", e)

    # 用 onnxruntime 验证推理输出
    try:
        sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        inputs = {
            'visible_image': dummy_VI.numpy(),
            'infrared_image': dummy_IR.numpy()
        }
        outs = sess.run(None, inputs)
        out = outs[0]
        print(f"ONNX模型验证: 输出 shape = {out.shape}, 值范围: [{out.min():.6f}, {out.max():.6f}]")
    except Exception as e:
        print("⚠️ onnxruntime 推理失败：", e)

    return onnx_path




if __name__ == "__main__":
    # 1. 分析checkpoint
    debug_checkpoint_structure()

    # 2. 测试PyTorch模型
    success, model = test_pytorch_model()

    if success:
        # 3. 导出工作模型
        new_model_path = export_working_model(model)
        print(f"\n🎉 成功创建工作模型: {new_model_path}")
    else:
        print("\n❌ PyTorch模型测试失败，需要进一步调试")