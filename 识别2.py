"""
YOLOv8 摄像头实时检测脚本
加载训练好的模型，只显示指定的物体类别
"""

import cv2
import torch
from ultralytics import YOLO
import numpy as np

# ==================== 配置参数 ====================
MODEL_PATH = 'runs/detect/custom_train/weights/best.pt'  # 训练好的模型路径
CAMERA_INDEX = 0  # 摄像头索引（0为默认）
CONF_THRESHOLD = 0.3  # 置信度阈值

# 指定要显示的物体名称（只能显示模型已训练的类别）
# 如果填 ['all'] 则显示所有类别
SHOW_CLASSES = ['cat', 'dog']  # 只显示猫和狗

# 显示设置
SHOW_CONTRAST = True  # 是否显示图像对比度
FONT_SCALE = 0.7  # 字体大小
BOX_COLORS = {  # 自定义每个类别的颜色 (BGR格式)
    'cat': (0, 255, 0),  # 绿色
    'dog': (255, 0, 0),  # 蓝色
}
DEFAULT_COLOR = (0, 0, 255)  # 默认红色


# ====================================================

def calculate_contrast(image):
    """计算图像对比度（标准差法）"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    std = np.std(gray)
    # 归一化到0-100
    contrast = min(100, (std / 128) * 100)
    return contrast


def draw_custom_boxes(frame, boxes, class_names, show_classes):
    """
    自定义绘制检测框
    只绘制show_classes中指定的类别
    """
    annotated = frame.copy()
    detected_count = 0

    if boxes is None or len(boxes) == 0:
        return annotated, 0

    for box in boxes:
        # 获取类别ID和名称
        cls_id = int(box.cls[0])
        cls_name = class_names[cls_id]

        # 检查是否在显示列表中
        if show_classes != ['all'] and cls_name not in show_classes:
            continue

        # 获取坐标和置信度
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])

        # 过滤低置信度
        if conf < CONF_THRESHOLD:
            continue

        # 获取颜色
        color = BOX_COLORS.get(cls_name, DEFAULT_COLOR)

        # 绘制矩形框
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # 准备标签文本
        label = f"{cls_name} {conf:.2f}"

        # 计算标签背景大小
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, 2)

        # 绘制标签背景
        cv2.rectangle(annotated, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)

        # 绘制标签文本
        cv2.putText(annotated, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (255, 255, 255), 2)

        detected_count += 1

    return annotated, detected_count


def main():
    print("\n" + "=" * 60)
    print("YOLOv8 摄像头实时检测")
    print("=" * 60)

    # 1. 检查设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    # 2. 加载模型
    try:
        model = YOLO(MODEL_PATH)
        model.to(device)
        print(f"✅ 模型加载成功: {MODEL_PATH}")
        print(f"   模型可识别类别: {model.names}")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 3. 检查显示类别是否在模型中
    if SHOW_CLASSES != ['all']:
        for cls in SHOW_CLASSES:
            if cls not in model.names.values():
                print(f"⚠️ 警告: '{cls}' 不在模型中，将忽略")
        # 过滤出存在的类别
        valid_classes = [cls for cls in SHOW_CLASSES if cls in model.names.values()]
        if valid_classes:
            SHOW_CLASSES = valid_classes
            print(f"   将显示: {SHOW_CLASSES}")
        else:
            print("   没有有效类别，将显示所有类别")
            SHOW_CLASSES = ['all']

    # 4. 打开摄像头
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("❌ 无法打开摄像头")
        return

    # 设置分辨率（可选）
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"摄像头分辨率: {width}x{height}")

    print("\n📷 按 'q' 退出")
    print("  按 's' 保存截图")
    print("  按 'c' 切换对比度显示")
    print("=" * 60)

    show_contrast = SHOW_CONTRAST
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法获取帧")
            break

        frame_count += 1

        # 5. 模型推理（每帧都推理，或者跳帧加速）
        results = model(frame, conf=CONF_THRESHOLD, device=device, verbose=False)

        # 6. 绘制检测结果（自定义绘制）
        boxes = results[0].boxes
        annotated_frame, detected_count = draw_custom_boxes(
            frame, boxes, model.names, SHOW_CLASSES
        )

        # 7. 显示信息
        # 左上角：检测数量
        cv2.putText(annotated_frame, f"Objects: {detected_count}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # 显示FPS
        fps = 30  # 可以计算真实FPS
        cv2.putText(annotated_frame, f"FPS: {fps}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # 显示当前显示的类别
        show_text = "ALL" if SHOW_CLASSES == ['all'] else ', '.join(SHOW_CLASSES)
        cv2.putText(annotated_frame, f"Showing: {show_text}",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # 8. 显示对比度
        if show_contrast:
            contrast_val = calculate_contrast(frame)
            cv2.putText(annotated_frame, f"Contrast: {contrast_val:.1f}%",
                        (width - 200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # 9. 显示画面
        cv2.imshow('YOLOv8 实时检测 (按q退出)', annotated_frame)

        # 10. 键盘控制
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite(f'screenshot_{frame_count}.jpg', annotated_frame)
            print(f"✅ 截图已保存: screenshot_{frame_count}.jpg")
        elif key == ord('c'):
            show_contrast = not show_contrast
            print(f"对比度显示: {'开启' if show_contrast else '关闭'}")

    cap.release()
    cv2.destroyAllWindows()
    print("\n👋 已退出")


if __name__ == '__main__':
    main()