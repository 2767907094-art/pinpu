import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. 设置中文字体（Windows系统）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 2. 读取数据
print("正在读取数据...")
X = pd.read_csv('IMS_清洗后特征_X.csv')
y = pd.read_csv('IMS_清洗后标签_y.csv')

# 确保标签是一维数组
y = y.iloc[:, 0] if y.shape[1] > 0 else y.values.ravel()

print(f"数据形状: X={X.shape}, y={y.shape}")

# 3. 计算统一的Y轴范围（使用所有数据的最大值）
all_features = X.values.flatten()
y_max = np.max(all_features) * 1.1  # 增加10%的余量
y_min = 0
x_max = X.shape[1]  # 频率点数
x_min = 0

print(f"统一坐标轴范围: X=[{x_min}, {x_max}], Y=[{y_min:.6f}, {y_max:.6f}]")

# 4. 创建输出目录
for label_name in ['健康', '预警', '故障']:
    os.makedirs(f'spectrum_images/{label_name}', exist_ok=True)

# 5. 生成统一坐标轴的频谱图
for i in range(len(X)):
    features = X.iloc[i].values
    label = int(y.iloc[i])
    
    # 创建图形
    plt.figure(figsize=(10, 6))
    
    # 绘制频谱
    plt.plot(features, linewidth=1.5)
    
    # 设置统一坐标轴
    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    
    # 添加标签和标题
    plt.xlabel('频率 (Hz)')
    plt.ylabel('幅值')
    
    # 根据标签设置颜色和标题
    if label == 0:
        plt.title(f'健康状态 - 样本 {i}', fontsize=14)
        plt.gca().set_facecolor('#f0f9f0')  # 浅绿色背景
        line_color = 'green'
    elif label == 1:
        plt.title(f'预警状态 - 样本 {i}', fontsize=14)
        plt.gca().set_facecolor('#fff8e1')  # 浅黄色背景
        line_color = 'orange'
    else:  # label == 2
        plt.title(f'故障状态 - 样本 {i}', fontsize=14)
        plt.gca().set_facecolor('#ffebee')  # 浅红色背景
        line_color = 'red'
    
    # 重新绘制线条以应用颜色
    plt.gca().lines[0].set_color(line_color)
    
    # 添加网格
    plt.grid(True, alpha=0.3)
    
    # 保存图片
    label_names = ['健康', '预警', '故障']
    filename = f'spectrum_images/{label_names[label]}/sample_{i:04d}.png'
    plt.savefig(filename, dpi=100, bbox_inches='tight')
    plt.close()
    
    # 进度显示
    if (i + 1) % 100 == 0:
        print(f"已生成 {i + 1} 张图片...")

print(f"完成！共生成 {len(X)} 张频谱图")
print("图片保存在 spectrum_images/ 目录下")