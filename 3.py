
import cv2
import torch
from ultralytics import YOLO
import numpy as np

# ==================== 配置参数 ====================
MODEL_PATH = 'yolov8n.pt'  # 模型路径
CAMERA_INDEX = 0  # 摄像头
CONF_THRESHOLD = 0.25  # 置信度阈值

# ===== 物体类别 =====
TARGET_CLASSES = ['bottle']


# =================================================

def main():
    # 1. 检查设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    # 2. 加载模型
    model = YOLO(MODEL_PATH)
    model.to(device)

    # 获取模型的所有类别名称
    all_class_names = model.names  # 格式: {0: 'cat', 1: 'dog', 2: 'person', ...}
    print(f"模型支持的全部类别: {list(all_class_names.values())}")

    # 获取目标类别的ID列表（提前转换，提高效率）
    target_ids = []
    for name in TARGET_CLASSES:
        for id, class_name in all_class_names.items():
            if class_name == name:
                target_ids.append(id)
                break
        else:
            print(f"⚠️ 警告: 类别 '{name}' 不在模型类别中，请检查拼写")

    if not target_ids:
        print("❌ 错误: 没有有效的目标类别，请检查 TARGET_CLASSES 配置")
        return

    print(f"🎯 只显示以下类别: {TARGET_CLASSES} (ID: {target_ids})")

    # 3. 打开摄像头
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("错误：无法打开摄像头")
        return

    print("\n按 'q' 退出，按 's' 保存当前帧")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 4. 模型推理
        results = model(frame, conf=CONF_THRESHOLD, device=device)

        # 5. 获取检测结果
        boxes = results[0].boxes
        if len(boxes) > 0:
            # 获取所有检测框的类别ID、置信度和坐标
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            xyxy = boxes.xyxy.cpu().numpy()

            # 6. 只保留目标类别
            valid_indices = [i for i, cls_id in enumerate(cls_ids) if cls_id in target_ids]

            # 7. 在原始帧上绘制（只绘制目标类别）
            for i in valid_indices:
                x1, y1, x2, y2 = xyxy[i].astype(int)
                conf = confs[i]
                cls_id = cls_ids[i]
                class_name = all_class_names[cls_id]

                # 绘制检测框（绿色）
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # 绘制标签（类别名 + 置信度）
                label = f"{class_name} {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # 8. 在左上角显示检测统计信息
        # 显示目标物体数量（只统计你指定的类别）
        target_count = len(valid_indices) if len(boxes) > 0 else 0
        cv2.putText(frame, f"Target Objects: {target_count}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # 显示所有物体的总数（可选，用于调试）
        total_count = len(boxes) if len(boxes) > 0 else 0
        cv2.putText(frame, f"Total Objects: {total_count}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)

        # 9. 显示画面
        cv2.imshow('YOLOv8 实时检测 (仅显示指定物体)', frame)

        # 10. 键盘控制
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite('screenshot_filtered.jpg', frame)
            print("截图已保存为 screenshot_filtered.jpg")

    cap.release()
    cv2.destroyAllWindows()
    print("已退出")


if __name__ == '__main__':
    main()