import pandas as pd
import numpy as np
import os
from scipy.fftpack import fft
from scipy.signal import hilbert

# 原始数据路径
base_path = r'D:\pinpu\IMS\2nd_test\2nd_test'
# 数据集保存路径
save_path = r'D:\pinpu'

def process_and_clean_spectrum(file_path):
    """
    核心函数：包含从原始信号到高质量特征的所有清洗步骤
    """
    # 【清洗步骤 1：数据接入与结构化】
    # 原始数据是Tab分隔的文本，只取第1列(Bearing 1)，剔除无关传感器数据，降低维度噪声
    df = pd.read_table(file_path, header=None, usecols=[0])
    sig = df[0].values
    
    # 【清洗步骤 2：时域零均值化 (De-meaning)】
    # 物理意义：减去均值。目的是消除传感器的直流偏置(DC Offset)和零点漂移。
    # 如果不清洗，频谱0Hz处会出现巨大峰值，干扰所有频率的能量比例。
    sig_cleaned = sig - np.mean(sig)
    
    # 【清洗步骤 3：包络解调清洗 (Hilbert Transform)】
    # 物理意义：通过希尔伯特变换去除高频载波。
    # 目的：原始信号中故障冲击很微弱，且被背景噪声覆盖。包络化能“洗掉”无关的高频成分，
    # 只提取出反映故障本质的周期性冲击轮廓（这就是深度清洗）。
    analytic_signal = hilbert(sig_cleaned)
    amplitude_envelope = np.abs(analytic_signal)
    
    # 【清洗步骤 4：再次清洗包络线的直流分量】
    # 目的：包络提取后会产生新的偏移，再次减均值是为了让频谱只展示振动变化，不展示静态能量。
    envelope_cleaned = amplitude_envelope - np.mean(amplitude_envelope)
    
    # 【清洗步骤 5：加窗处理以清洗频谱泄露 (Windowing)】
    # 物理意义：给信号加汉宁窗 (Hanning Window)。
    # 目的：由于截断信号首尾不连续，FFT会产生虚假频率（频谱泄露）。
    # 加窗通过强制首尾归零，清洗掉这些虚假的“毛刺”频率，让特征峰更锐利。
    N = len(envelope_cleaned)
    windowed_sig = envelope_cleaned * np.hanning(N)
    
    # 执行快速傅里叶变换
    yf = fft(windowed_sig)
    
    # 【清洗步骤 6：幅值归一化与单边修正】
    # 目的：统一量纲。乘以 2.0/N 是为了让幅值具有真实的物理含义(g)，
    # 这样不同时间采样的样本之间才具有可比性，消除了由于采样点数导致的幅值差异。
    amplitude = np.abs(yf[:N//2]) * 2.0 / N
    
    # 【清洗步骤 7：频域剪裁 (Pruning)】
    # 目的：只保留 0-1000Hz 的数据。
    # 理由：根据物理计算，轴承核心故障频率都在这一段。1000Hz以上的主要是随机高频噪声。
    # 这一步通过“裁剪”无关频段，极大提升了数据集的信噪比和存储效率。
    return amplitude[:1000]

# --- 批量处理逻辑 ---
try:
    # 自动获取所有文件并排序（保证时间线逻辑）
    all_files = sorted([f for f in os.listdir(base_path) if os.path.isfile(os.path.join(base_path, f))])
    
    X_data = []
    y_label = []
    
    print(f"开始高质量数据集建设...")

    for i, f in enumerate(all_files):
        file_full_path = os.path.join(base_path, f)
        
        # 调用包含清洗逻辑的函数
        feature = process_and_clean_spectrum(file_full_path)
        X_data.append(feature)
        
        # 【清洗步骤 8：语义标注清洗 (Labeling Alignment)】
        # 物理意义：基于全寿命趋势图(RMS)进行标签划分。
        # 目的：清洗掉“模糊状态”。手动根据物理突变点划分健康(0)、预警(1)、故障(2)，
        # 确保每个数字标签都对应真实的物理状态，而不是盲目按时间平分。
        if i < 700:
            y_label.append(0) # 健康阶段：信号非常平稳
        elif i < 900:
            y_label.append(1) # 预警阶段：能量开始缓慢上升
        else:
            y_label.append(2) # 故障阶段：能量发生指数级爆发
            
    # 保存结果
    X_df = pd.DataFrame(X_data)
    y_df = pd.DataFrame(y_label, columns=['状态标签'])
    
    X_df.to_csv(os.path.join(save_path, 'IMS_清洗后特征_X.csv'), index=False)
    y_df.to_csv(os.path.join(save_path, 'IMS_清洗后标签_y.csv'), index=False)

    print("\n[完成] 高质量数据集已导出，包含 8 个核心清洗与标准化环节。")

except Exception as e:
    print(f"建设失败: {e}")