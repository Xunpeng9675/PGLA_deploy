import os
import sys

print("=== 环境诊断 ===")
print("1. Python可执行文件:", sys.executable)
print("2. Python路径:", sys.prefix)
print("3. Conda环境:", os.getenv('CONDA_DEFAULT_ENV', '未设置'))
print("4. 环境目录:", os.getenv('CONDA_PREFIX', '未设置'))

# 关键测试：检查是否在正确的环境中
expected_path = r"D:\anaconda3\envs\fusion_deploy"
actual_path = sys.prefix

if expected_path.lower() in actual_path.lower():
    print("✅ 环境激活正确！")
else:
    print("❌ 环境未正确激活")