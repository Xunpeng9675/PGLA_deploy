# debug_compare_with_loader.py
# 依赖: torch, onnxruntime, pillow, numpy
# 请确保 PGLA_Fusion.py 在同目录或能被 import
import os
import torch
import numpy as np
from PIL import Image
import onnxruntime as ort

# 引用你上传的网络结构文件（我基于该文件编写 loader / wrapper）
# 文件：PGLA_Fusion.py。引用标注： :contentReference[oaicite:1]{index=1}
from PGLA_Fusion import DualStreamContextEncoder, DualStreamContextDecoder, SemanticFeatureEncoder, ProgressiveTextureEncoder

# ----------------------------
# 配置（请按需修改）
# ----------------------------
CHECKPOINT_PATH = "7修改训练文件mkmmd_batch4_epoch5_WIN11_cuda1_v2_4.pth"   # <- 改成你的 checkpoint 路径
ONNX_PATH = "models/pgla_fusion_working.onnx"         # 你导出的 onnx 路径
VIS_EXAMPLE = "00004N.png"         # 可见光示例图（单通道灰度或RGB均可）
IR_EXAMPLE  = "100004N.png"        # 红外示例图
OUT_DIR = "debug_out"
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------
# 简单包装器：把你的子模块组合成可调用模型
# ----------------------------
import torch.nn as nn

class PGLAWrapper(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.encoder = DualStreamContextEncoder(inp_channels=1, dim=dim)
        self.decoder = DualStreamContextDecoder(inp_channels=1, dim=dim)
        self.base_fuse = SemanticFeatureEncoder(dim=dim)
        self.detail_fuse = ProgressiveTextureEncoder(num_layers=2, dim=dim)

        # 如果你以后想用 concat 并降通道，可打开下面的 1x1 conv（可选）
        # self.reduce_after_concat = nn.Conv2d(2*dim, dim, kernel_size=1, stride=1, padding=0)

    def forward(self, vi, ir):
        # vi, ir: (N,C,H,W)
        v_base, v_detail, _ = self.encoder(vi)
        r_base, r_detail, _ = self.encoder(ir)

        # ------------ 关键改动：用平均融合而非 cat 以保持通道数一致 ------------
        fused_base = (v_base + r_base) * 0.5
        fused_detail = (v_detail + r_detail) * 0.5

        # 如果你坚持 concat + 降通道，注释上面两行，启用下面两行（并确保 reduce_after_concat 存在）
        # fused_base = torch.cat([v_base, r_base], dim=1)
        # fused_base = self.reduce_after_concat(fused_base)

        out, _ = self.decoder(vi, fused_base, fused_detail)
        return out

# --------- 改进的 load_model 中子模块加载方法（按包含关键字匹配，而非开头精确匹配） ---------

def load_model(checkpoint_path=CHECKPOINT_PATH, device='cpu'):
    assert os.path.exists(checkpoint_path), f"Checkpoint 未找到: {checkpoint_path}"
    ck = torch.load(checkpoint_path, map_location='cpu')

    # 兼容不同 checkpoint 封装
    if isinstance(ck, dict):
        for key in ('state_dict', 'model', 'net', 'params'):
            if key in ck and isinstance(ck[key], dict):
                state_dict = ck[key]
                break
        else:
            state_dict = ck
    else:
        state_dict = ck

    # 去掉 module. 前缀（如果有）
    new_sd = {}
    for k, v in state_dict.items():
        nk = k
        if k.startswith("module."):
            nk = k.replace("module.", "", 1)
        new_sd[nk] = v

    model = PGLAWrapper(dim=64)

    # 更灵活的子模块加载函数：
    # - 通过查找包含 prefix 的所有键来收集权重
    # - 把这些键裁剪为子模块内部的键名（即去掉包含 prefix 之前的部分）
    def load_submodule_fuzzy(prefix, module):
        found = {}
        for fullk, val in new_sd.items():
            # 如果键中包含 prefix（如 encoder_level1、encoder_level2 等），则认为属于该子模块
            if prefix in fullk:
                # 找到 prefix 在 fullk 中的第一次出现位置，然后取后面的部分作为子key
                idx = fullk.find(prefix)
                subk = fullk[idx + len(prefix) + 1:] if (idx + len(prefix) + 1) < len(fullk) else ""
                # 如果 subk 为空，可能是 prefix 就是 key（例如 'encoder.weight'），尝试直接用尾部
                if subk == "":
                    # 收集去掉 prefix + '.' 的键（如果存在）
                    parts = fullk.split(prefix + ".", 1)
                    if len(parts) == 2:
                        subk = parts[1]
                    else:
                        subk = fullk  # 兜底
                # 如果得到的 subk 为空或不合理，直接尝试用原 fullk（一些 checkpoint key 已经是 encoder.xxx）
                if subk == "":
                    subk = fullk
                found[subk] = val

        if len(found) == 0:
            print(f"⚠️ checkpoint 中未找到包含关键字 '{prefix}' 的键（请检查 checkpoint 的 key 命名）")
            return

        # 试着加载，有可能需要进一步调整 key 的裁剪策略
        res = module.load_state_dict(found, strict=False)
        print(f"加载子模块（模糊匹配） '{prefix}': 找到 {len(found)} 个键，missing {len(res.missing_keys)}，unexpected {len(res.unexpected_keys)}")
        if len(res.missing_keys) > 0:
            # 打印部分 missing_keys 以便调试
            print("  missing keys 示例:", res.missing_keys[:6])

    # 依次尝试加载
    load_submodule_fuzzy("encoder", model.encoder)
    load_submodule_fuzzy("decoder", model.decoder)
    load_submodule_fuzzy("base_fuse", model.base_fuse)
    load_submodule_fuzzy("detail_fuse", model.detail_fuse)

    model.to(device)
    model.eval()
    print("✅ 模型构建并加载完成（PGLAWrapper）。")
    return model

# ----------------------------
# 工具：加载并预处理示例图像
# ----------------------------
def load_image_pair(vis_path, ir_path, size=(128,128)):
    # 返回 (vi_tensor, ir_tensor, vi_np, ir_np)
    vi = Image.open(vis_path).convert("L")
    ir = Image.open(ir_path).convert("L")
    vi = vi.resize(size)
    ir = ir.resize(size)
    vi_arr = np.array(vi).astype(np.float32) / 255.0
    ir_arr = np.array(ir).astype(np.float32) / 255.0
    # NCHW
    vi_t = torch.from_numpy(vi_arr).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    ir_t = torch.from_numpy(ir_arr).unsqueeze(0).unsqueeze(0)
    return vi_t, ir_t, vi_arr, ir_arr

def save_image(np_arr, path):
    # np_arr expected HxW or CxHxW in 0-1
    if np_arr.ndim == 3 and np_arr.shape[0] in (1,3):
        arr = np_arr.transpose(1,2,0)
    else:
        arr = np_arr
    arr = np.clip(arr, 0.0, 1.0) * 255.0
    Image.fromarray(arr.astype(np.uint8)).save(path)

# ----------------------------
# 主比较流程
# ----------------------------
def compare(pytorch_model, onnx_path=ONNX_PATH, vis_path=VIS_EXAMPLE, ir_path=IR_EXAMPLE):
    vi_t, ir_t, vi_np, ir_np = load_image_pair(vis_path, ir_path, size=(128,128))
    # PyTorch 推理
    with torch.no_grad():
        out_pt = pytorch_model(vi_t, ir_t)
    if isinstance(out_pt, (list, tuple)):
        out_pt = out_pt[0]
    out_pt_np = out_pt.cpu().numpy()
    print("PyTorch 输出 shape:", out_pt_np.shape, "min/max/mean:", out_pt_np.min(), out_pt_np.max(), out_pt_np.mean())
    save_image(out_pt_np[0,0], os.path.join(OUT_DIR, "pytorch_fused.png"))

    # ONNX 推理
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_names = [i.name for i in sess.get_inputs()]
    print("ONNX 输入 names:", input_names)
    # Map inputs by order (assumes export 时 input_names = ['visible_image','infrared_image'])
    onnx_inputs = {
        input_names[0]: vi_t.numpy().astype(np.float32),
        input_names[1]: ir_t.numpy().astype(np.float32),
    }
    try:
        outs = sess.run(None, onnx_inputs)
    except Exception as e:
        print("❌ onnxruntime 推理失败：", e)
        return
    out_onnx = outs[0]
    print("ONNX 输出 shape:", out_onnx.shape, "min/max/mean:", out_onnx.min(), out_onnx.max(), out_onnx.mean())
    save_image(out_onnx[0,0], os.path.join(OUT_DIR, "onnx_fused.png"))

    # 差异计算
    if out_pt_np.shape != out_onnx.shape:
        print("⚠️ 输出 shape 不一致：PyTorch", out_pt_np.shape, "ONNX", out_onnx.shape)
    diff = out_pt_np.astype(np.float32) - out_onnx.astype(np.float32)
    print("差异统计 L1 mean:", np.mean(np.abs(diff)), "L2:", np.sqrt(np.mean(diff**2)), "max_abs:", np.max(np.abs(diff)))
    diff_vis = np.abs(diff[0,0])
    diff_vis = (diff_vis - diff_vis.min()) / (diff_vis.max() - diff_vis.min() + 1e-8)
    save_image(diff_vis, os.path.join(OUT_DIR, "diff_abs_norm.png"))
    print("对比结果已保存到", OUT_DIR)

# ----------------------------
# 执行入口
# ----------------------------
if __name__ == "__main__":
    # 加载 PyTorch 模型（注意：请先修改 CHECKPOINT_PATH）
    model = load_model(CHECKPOINT_PATH, device='cpu')

    # 如果 ONNX 不存在，提示你先导出模型；如果存在则直接比较
    if not os.path.exists(ONNX_PATH):
        print(f"警告：未找到 ONNX 文件 {ONNX_PATH} 。请先按修正版导出 ONNX（opset>=18，固定尺寸），再运行本脚本以对比。")
    else:
        compare(model, ONNX_PATH, VIS_EXAMPLE, IR_EXAMPLE)
