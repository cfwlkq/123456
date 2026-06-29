"""
YOLOv8 从头训练脚本 - 只识别指定物体
使用 yolov8n.yaml（随机初始化权重），不会继承官方COCO的识别能力
"""

import os
import yaml
import torch
from ultralytics import YOLO
from pathlib import Path
import shutil
from sklearn.model_selection import train_test_split

# ==================== 配置参数（请修改）====================
DATA_DIR = './dataset'  # 原始数据集路径（含images/和labels/）
CLASS_NAMES = ['pla']  # 你要识别的物体名称（只能识别这些）
MODEL_SIZE = 'n'  # 模型大小: n/s/m/l/x
EPOCHS = 200  # 训练轮数（从头训练建议200+）
IMGSZ = 640  # 图片尺寸
BATCH = 16  # 批次大小（根据显存调整）


# =========================================================

def prepare_dataset(data_dir, train_ratio=0.8, val_ratio=0.2):
    """准备YOLO格式数据集"""
    print("\n📂 准备数据集...")

    images_dir = Path(data_dir) / 'images'
    labels_dir = Path(data_dir) / 'labels'

    if not images_dir.exists():
        raise FileNotFoundError(f"图片目录不存在: {images_dir}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"标注目录不存在: {labels_dir}")

    # 获取所有图片
    image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png')) + list(images_dir.glob('*.jpeg'))
    image_names = [f.stem for f in image_files]

    # 检查标注文件
    valid_images = []
    for name in image_names:
        label_file = labels_dir / f"{name}.txt"
        if label_file.exists():
            valid_images.append(name)

    print(f"✅ 找到 {len(valid_images)} 张有效图片")

    if len(valid_images) < 50:
        print(f"⚠️ 警告: 只有 {len(valid_images)} 张图片，建议每类至少500张")

    # 划分数据集
    train_names, val_names = train_test_split(
        valid_images,
        test_size=val_ratio,
        random_state=42
    )

    print(f"训练集: {len(train_names)} 张")
    print(f"验证集: {len(val_names)} 张")

    # 创建YOLO标准目录
    yolo_data_dir = Path('./yolo_dataset')
    for split in ['train', 'val']:
        (yolo_data_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
        (yolo_data_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)

    # 复制文件
    def copy_files(name_list, split):
        for name in name_list:
            # 复制图片
            src_img = images_dir / f"{name}.jpg"
            if not src_img.exists():
                src_img = images_dir / f"{name}.png"
            if not src_img.exists():
                src_img = images_dir / f"{name}.jpeg"
            dst_img = yolo_data_dir / 'images' / split / f"{name}.jpg"
            shutil.copy2(src_img, dst_img)

            # 复制标注
            src_label = labels_dir / f"{name}.txt"
            dst_label = yolo_data_dir / 'labels' / split / f"{name}.txt"
            shutil.copy2(src_label, dst_label)

    copy_files(train_names, 'train')
    copy_files(val_names, 'val')

    print(f"✅ 数据集已准备: {yolo_data_dir}")
    return yolo_data_dir


def create_data_yaml(data_dir, class_names, output_path='data.yaml'):
    """创建data.yaml配置文件"""
    print("\n📝 创建配置文件...")

    data_config = {
        'path': str(data_dir.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'nc': len(class_names),
        'names': class_names
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        yaml.dump(data_config, f, allow_unicode=True, default_flow_style=False)

    print(f"✅ 配置文件已创建: {output_path}")
    print(f"   类别数: {len(class_names)}")
    print(f"   类别名: {class_names}")
    return output_path


def train_model(data_yaml, model_size='n', epochs=200, imgsz=640, batch=16):
    """从头训练模型"""
    print("\n🚀 开始训练（从头训练，不加载预训练权重）...")
    print("=" * 60)

    # 关键：使用 .yaml 文件，而不是 .pt 文件
    # 这样只会加载网络架构，权重随机初始化
    model = YOLO(f'yolov8{model_size}.yaml')

    # 开始训练
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device='auto',
        workers=4,
        patience=50,
        save=True,
        save_period=20,
        amp=True,
        project='runs/detect',
        name='custom_train',
        exist_ok=True,
        pretrained=False,  # 关键：不使用预训练权重
        optimizer='auto',
        lr0=0.01,  # 从头训练用0.01
        weight_decay=0.0005,
        warmup_epochs=3,
        cos_lr=True
    )

    print("\n✅ 训练完成!")
    print(f"模型保存位置: runs/detect/custom_train/weights/")
    return model


def evaluate_model(model_path, data_yaml):
    """评估模型"""
    print("\n📊 评估模型...")
    print("=" * 60)

    model = YOLO(model_path)
    metrics = model.val(data=data_yaml, imgsz=640, batch=16)

    print(f"\n📈 评估结果:")
    print(f"   mAP50: {metrics.box.map50:.4f}")
    print(f"   mAP50-95: {metrics.box.map:.4f}")
    print(f"   Precision: {metrics.box.mp:.4f}")
    print(f"   Recall: {metrics.box.mr:.4f}")

    return metrics


def main():
    print("\n" + "=" * 60)
    print("YOLOv8 从头训练 - 只识别指定物体")
    print("=" * 60)

    try:
        # 1. 检查GPU
        if torch.cuda.is_available():
            print(f"✅ GPU可用: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠️ 使用CPU训练（速度较慢）")

        # 2. 准备数据集
        yolo_data_dir = prepare_dataset(DATA_DIR)

        # 3. 创建配置文件
        data_yaml = create_data_yaml(yolo_data_dir, CLASS_NAMES)

        # 4. 训练模型（从头训练）
        model = train_model(
            data_yaml=data_yaml,
            model_size=MODEL_SIZE,
            epochs=EPOCHS,
            imgsz=IMGSZ,
            batch=BATCH
        )

        # 5. 评估模型
        best_model = 'runs/detect/custom_train/weights/best.pt'
        metrics = evaluate_model(best_model, data_yaml)

        print("\n" + "=" * 60)
        print("🎉 训练完成！")
        print("=" * 60)
        print(f"最佳模型: {best_model}")
        print(f"mAP50: {metrics.box.map50:.4f}")
        print("\n现在可以运行 camera_detect.py 进行摄像头识别")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()