import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.fftpack import fft
from scipy.signal import hilbert
import os

plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False 

base_path = r'D:\pinpu\IMS\2nd_test\2nd_test'

def get_envelope_spectrum(sig, fs=20480):
    """【教学核心】计算信号的包络谱"""
    # 1. 希尔伯特变换提取包络线
    analytic_signal = hilbert(sig)
    amplitude_envelope = np.abs(analytic_signal)
    # 2. 对包络线去直流并做FFT
    envelope_sig = amplitude_envelope - np.mean(amplitude_envelope)
    N = len(envelope_sig)
    yf = fft(envelope_sig * np.hanning(N))
    amp = np.abs(yf[:N//2]) * 2.0 / N
    xf = np.linspace(0.0, fs/2, N//2)
    return xf, amp

try:
    all_files = sorted([f for f in os.listdir(base_path) if os.path.isfile(os.path.join(base_path, f))])
    
    print("正在扫描全寿命趋势...")
    rms_list = []
    for f in all_files:
        df_temp = pd.read_table(os.path.join(base_path, f), header=None, usecols=[0])
        rms_list.append(np.sqrt(np.mean(df_temp[0].values**2)))
    
    # 自动定位
    max_idx = np.argmax(rms_list)
    file_h = os.path.join(base_path, all_files[0])
    file_f = os.path.join(base_path, all_files[max_idx])

    # 获取原始轴承数据
    sig_h = pd.read_table(file_h, header=None)[0].values
    sig_f = pd.read_table(file_f, header=None)[0].values

    # 计算包络谱
    xf, env_h = get_envelope_spectrum(sig_h - np.mean(sig_h))
    _, env_f = get_envelope_spectrum(sig_f - np.mean(sig_f))

    # --- 绘图：全寿命趋势 + 包络对比 ---
    plt.figure(figsize=(15, 12))

    # 图1：全寿命能量趋势（教科书中的典型案例图）
    plt.subplot(3, 1, 1)
    plt.plot(rms_list, color='gray', alpha=0.6)
    plt.scatter([0, max_idx], [rms_list[0], rms_list[max_idx]], color=['blue', 'red'], zorder=5)
    plt.title("图A：轴承全寿命周期能量趋势 (RMS)", fontsize=14)
    plt.xlabel("样本序号 (随时间推进)")
    plt.ylabel("有效值 (RMS)")
    plt.annotate('健康起始点', (0, rms_list[0]), xytext=(50, 0.1), arrowprops=dict(arrowstyle='->'))
    plt.annotate('故障巅峰点', (max_idx, rms_list[max_idx]), xytext=(max_idx-200, 0.4), arrowprops=dict(arrowstyle='->'))

    # 图2：健康包络谱
    plt.subplot(3, 1, 2)
    plt.plot(xf, env_h, color='#2c7bb6')
    plt.title("图B：健康状态-包络谱 (几乎没有特征峰)", fontsize=14)
    plt.xlim(0, 1000) # 轴承故障频率通常在低频
    plt.ylim(0, 0.05)
    plt.ylabel("幅值")

    # 图3：故障包络谱
    plt.subplot(3, 1, 3)
    plt.plot(xf, env_f, color='#d7191c')
    plt.title("图C：严重故障-包络谱 (清晰的特征频率峰值！)", fontsize=14)
    # 标注外圈故障频率（约231Hz及其倍频）
    plt.axvline(x=231, color='orange', linestyle='--', alpha=0.7, label='理论外圈故障频率 BPFO')
    plt.xlim(0, 1000)
    plt.ylim(0, 0.05)
    plt.xlabel("频率 (Hz)")
    plt.ylabel("幅值")
    plt.legend()

    plt.tight_layout()
    plt.show()

except Exception as e:
    print(f"运行失败: {e}")