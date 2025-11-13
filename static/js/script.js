function predict() {
    const visibleFile = document.getElementById('visibleUpload').files[0];
    const infraredFile = document.getElementById('infraredUpload').files[0];

    if (!visibleFile || !infraredFile) {
        showError('请同时选择可见光图像和红外图像');
        return;
    }

    // 显示原图
    const visibleReader = new FileReader();
    visibleReader.onload = function(e) {
        document.getElementById('visibleImage').src = e.target.result;
    };
    visibleReader.readAsDataURL(visibleFile);

    const infraredReader = new FileReader();
    infraredReader.onload = function(e) {
        document.getElementById('infraredImage').src = e.target.result;
    };
    infraredReader.readAsDataURL(infraredFile);

    // 清空错误信息
    clearError();

    // 显示加载中
    document.getElementById('resultImage').src = '';
    document.getElementById('inferenceTime').textContent = '处理中...';

    // 创建FormData
    const formData = new FormData();
    formData.append('visible_file', visibleFile);
    formData.append('infrared_file', infraredFile);

    // 发送请求
    fetch('/predict', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            document.getElementById('visibleImage').src = data.visible_image;
            document.getElementById('infraredImage').src = data.infrared_image;
            document.getElementById('resultImage').src = data.result_image;
            document.getElementById('inferenceTime').textContent =
                `推理时间: ${data.inference_time}`;
            document.getElementById('inferenceTime').className = 'success';
        } else {
            showError(data.error);
        }
    })
    .catch(error => {
        showError('网络错误: ' + error.message);
    });
}

function showError(message) {
    document.getElementById('errorMessage').textContent = message;
}

function clearError() {
    document.getElementById('errorMessage').textContent = '';
}

// 选择文件后自动显示原图（保持彩色）
document.getElementById('visibleUpload').addEventListener('change', function(e) {
    const file = e.target.files[0];
    if (file) {
        const reader = new FileReader();
        reader.onload = function(e) {
            document.getElementById('visibleImage').src = e.target.result;
        };
        reader.readAsDataURL(file);

        // 清空结果
        document.getElementById('resultImage').src = '';
        document.getElementById('inferenceTime').textContent = '';
        clearError();
    }
});

document.getElementById('infraredUpload').addEventListener('change', function(e) {
    const file = e.target.files[0];
    if (file) {
        const reader = new FileReader();
        reader.onload = function(e) {
            document.getElementById('infraredImage').src = e.target.result;
        };
        reader.readAsDataURL(file);

        // 清空结果
        document.getElementById('resultImage').src = '';
        document.getElementById('inferenceTime').textContent = '';
        clearError();
    }
});