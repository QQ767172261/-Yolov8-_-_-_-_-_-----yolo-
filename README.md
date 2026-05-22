![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c98cc0cf04d5423db2be9bfcb6171975.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/dd4f0c1fa1824fdaab9ae767b4287809.png)
如何使用YOLOv8训练一个建筑工地安全图像数据集。该数据集包含以下类别和标注信息：

数据集介绍
类别	ID	描述
安全帽	0	安全帽
面罩	1	面罩
无安全帽	2	无安全帽
无面罩	3	无面罩
无安全背心	4	无安全背心
人	5	人
安全锥	6	安全锥
安全背心	7	安全背心
机械	8	机械
车辆	9	车辆
数据集划分
训练集：2605张图像
验证集：114张图像
测试集：82张图像
数据集格式
图像文件：存储在images/目录下，格式为.jpg。
标注文件：存储在labels/目录下，格式为.txt，符合YOLO格式（每个文件对应一张图像，文件中每一行表示一个目标的标注信息，格式为：类别ID 中心点X 中心点Y 宽度 高度）。
1. 创建数据集配置文件
创建一个名为 construction_safety.yaml 的文件，内容如下：

yaml
深色版本
# 数据集路径
train: ./dataset/images/train/
val: ./dataset/images/val/
test: ./dataset/images/test/

# 类别数量
nc: 10
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2f174a6898784aa4ab9af44275e1b746.png)

# 类别名称
names: ['安全帽', '面罩', '无安全帽', '无面罩', '无安全背心', '人', '安全锥', '安全背心', '机械', '车辆']
2. 安装必要的库
确保已经安装了 ultralytics 库和其他依赖项：

bash
深色版本
pip install ultralytics
3. 编写训练脚本
以下是一个详细的训练脚本：![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/dd659ae85a00469fbfe03d6bed63b9a7.png)


python
深色版本
import os
from ultralytics import YOLO

# 1. 加载预训练模型
model = YOLO('yolov8n.yaml')  # 你可以选择不同的预训练权重，如'yolov8s', 'yolov8m'等

# 2. 设置数据集路径
data_yaml_path = 'construction_safety.yaml'

# 3. 配置训练参数
training_config = {
    'data': data_yaml_path,  # 数据集配置文件路径
    'epochs': 100,  # 训练轮次
    'imgsz': 640,  # 输入图像大小
    'batch': 16,  # 批量大小
    'name': 'construction_safety_detection',  # 日志保存名称
    'patience': 50,  # 如果验证集上的性能没有提升，等待多少个epoch后停止训练
    'device': 'cuda',  # 使用GPU进行训练
    'cache': False,  # 是否缓存数据
    'project': 'runs/train',  # 项目保存路径
    'exist_ok': False,  # 如果项目已存在是否覆盖
    'save_period': -1,  # 每隔多少个epoch保存一次模型
    'rect': False,  # 是否使用矩形训练
    'cos_lr': False,  # 是否使用余弦退火学习率
    'label_smoothing': 0.0,  # 标签平滑
    'upload_dataset': False,  # 是否上传数据集到HUB
    'bbox_interval': -1,  # 每隔多少个epoch保存一次bbox
    'artifact_alias': 'latest'  # 保存的模型别名
}

# 4. 开始训练
results = model.train(**training_config)

# 5. 模型评估
metrics = model.val()

# 6. 保存模型
model.save('construction_safety_model.pt')

# 7. 可视化训练结果
if results:
    print("Training completed successfully!")
    print(f"Final validation metrics: {metrics}")
else:
    print("Training failed.")

# 8. 清理临时文件
if training_config['cache']:
    os.system('rm -rf runs/dataset_cache')

print("Training and evaluation complete.")
4. 运行训练脚本
将上述脚本保存为 train_construction_safety.py，然后在终端中运行：

bash
深色版本
python train_construction_safety.py
5. 监控训练过程
训练过程中，你可以在 runs/train/construction_safety_detection 目录下找到训练日志和模型保存文件。你可以使用TensorBoard等工具来监控训练过程：

bash
深色版本
tensorboard --logdir runs/train
6. 测试模型
训练完成后，你可以使用以下代码测试模型：

python
深色版本
from ultralytics import YOLO
import cv2

# 加载训练好的模型
model = YOLO('construction_safety_model.pt')

# 加载测试图像
test_image_path = 'path/to/test/image.jpg'
image = cv2.imread(test_image_path)

# 进行推理
results = model(image)

# 显示结果
for result in results:
    boxes = result.boxes  # 获取检测框
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0]  # 获取边界框坐标
        conf = box.conf  # 获取置信度
        cls = int(box.cls)  # 获取类别
        label = model.names[cls]  # 获取类别名称
        color = (0, 255, 0)  # 绿色框
        thickness = 2
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
        cv2.putText(image, f'{label} {conf:.2f}', (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

# 显示图像
cv2.imshow('Result', image)
cv2.waitKey(0)
cv2.destroyAllWindows()
7. 模型优化
如果你发现模型性能不佳，可以尝试以下方法进行优化：

数据增强：增加数据增强策略，如随机裁剪、翻转等。
调整超参数：调整学习率、批量大小、训练轮次等。
使用更强大的模型：尝试使用更大的YOLOv8模型，如yolov8l或yolov8x。
增加训练数据：如果可能，增加更多标注数据以提高模型泛化能力。
希望这些详细的步骤能帮助你成功训练建筑工地安全图像数据集
