"""
测试模型 D:\AI_Course\0819_yolo_2\homework_code\train_results\exp3\weights\best.pt
"""
from ultralytics import YOLO

print('加载模型...')
model = YOLO('D:/AI_Course/0819_yolo_2/homework_code/train_results/exp3/weights/best.pt')    # 加载微调后的yolo模型
print('模型加载完成。')

print('开始检测图片...')
results = model(source='test.png')
print('图片检测完成。')

for i,result in enumerate(results):   #
    result.save('test_output.png')   # 保存检测结果到test_output.png

    for j,box in enumerate(result.boxes):
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])
        x1,x2,y1,y2 = map(int,box.xyxy[0])

        print(f"目标{j+1}:{class_name} (置信度：{confidence:.2f})")
        print(f"位置:({x1},{y1}) ({x2},{y2})")

print('检测结束，检测结果已保存到test_output.png')

