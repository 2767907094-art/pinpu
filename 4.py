import os
import json

# ================= 配置区域 =================
# 1. 获取当前脚本所在目录的绝对路径，确保生成的路径是完整的
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 2. 图片根目录 (根据你的截图路径)
IMAGE_ROOT_DIR = os.path.join(BASE_DIR, "spectrum_images")

# 3. 输出的 JSON 文件名
OUTPUT_JSON = "spectrum_dataset.json"

# 4. 定义不同状态对应的回复文本 (你可以根据实际业务修改)
RESPONSES = {
    "故障": "该波形图在特定频率处（如200Hz附近）有明显的异常幅值突出，判断为电机轴承存在严重故障，建议停机检修。",
    "健康": "波形平稳，各项频率指标均在正常范围内，设备运行状态良好，处于健康状态。",
    "预警": "波形出现轻微异常波动，幅值有所上升，建议加强监测，防止故障进一步扩大。"
}
# ===========================================

def generate_json():
    dataset = []
    
    # 定义分类文件夹
    categories = ["故障", "健康", "预警"]
    
    count = 0
    for cat in categories:
        cat_path = os.path.join(IMAGE_ROOT_DIR, cat)
        
        # 检查文件夹是否存在
        if not os.path.exists(cat_path):
            print(f"跳过不存在的文件夹: {cat}")
            continue
            
        # 遍历文件夹下的图片
        files = [f for f in os.listdir(cat_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        # 排序一下，让结果更整齐
        files.sort()
        
        for file_name in files:
            # 构建图片的完整路径 (或者你也可以用相对路径，取决于你的模型训练代码要求)
            full_img_path = os.path.join(cat_path, file_name)
            
            # 构建单条数据
            item = {
                "instruction": "分析该波形图中的频率异常。",
                "input": "",
                "output": RESPONSES.get(cat, "检测到异常。"),
                "images": [full_img_path] # 注意：有些框架要求相对路径，如果是的话改为 [f"spectrum_images/{cat}/{file_name}"]
            }
            dataset.append(item)
            count += 1

    # 写入 JSON 文件
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print(f"成功生成 JSON 数据集！")
    print(f"总计处理图片: {count} 张")
    print(f"文件保存至: {os.path.join(BASE_DIR, OUTPUT_JSON)}")

if __name__ == "__main__":
    generate_json()