import os
import shutil
import cv2
import insightface
from insightface.app import FaceAnalysis
from tqdm import tqdm
from PIL import Image
import numpy as np

# ========== 用户设置 ==========
source_folder = r"source_path"
output_folder = "output_path"
threshold = 0.6  # 相似度阈值，越小越严格
# =============================

# 初始化人脸分析模型
print(" 正在加载人脸识别模型...")
try:
    app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
    app.prepare(ctx_id=0, det_size=(640, 640))
    print("人脸识别模型加载成功")
except Exception as e:
    print(f"人脸识别模型加载失败: {e}")
    exit()


def describe_image_simple(image_path):
    """简单的图片描述（基于文件名和基本特征）"""
    try:
        img = Image.open(image_path)
        width, height = img.size
        aspect_ratio = width / height

        # 基于宽高比和大小进行简单描述
        if aspect_ratio > 1.5:
            orientation = "横向"
        elif aspect_ratio < 0.7:
            orientation = "纵向"
        else:
            orientation = "方形"

        if width > 2000 or height > 2000:
            size_desc = "高分辨率"
        else:
            size_desc = "普通分辨率"

        # 获取文件名的简单描述
        filename = os.path.basename(image_path)
        name_without_ext = os.path.splitext(filename)[0]

        description = f"图片: {name_without_ext}, {orientation}, {size_desc}, 尺寸: {width}x{height}"
        return description
    except Exception as e:
        return f"图片描述失败: {e}"


def get_face_encoding(image_path):
    """提取人脸编码"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            print(f"❌ 无法读取图片: {image_path}")
            return None

        faces = app.get(img)
        if len(faces) > 1:
            print(f"⚠️ {os.path.basename(image_path)} 检测到多张人脸，使用第一张")
            return faces[0].embedding
        elif len(faces) == 1:
            return faces[0].embedding
        else:
            print(f"❌ {os.path.basename(image_path)} 未检测到人脸")
            return None
    except Exception as e:
        print(f"❌ {image_path} 处理失败：{e}")
        return None


def cosine_similarity(a, b):
    """计算余弦相似度"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# 创建输出目录
os.makedirs(output_folder, exist_ok=True)

# 获取图片文件
image_files = []
for f in os.listdir(source_folder):
    if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff")):
        image_files.append(os.path.join(source_folder, f))

if not image_files:
    print("⚠️ 没有找到任何图片。")
    exit()

print(f"📸 共找到 {len(image_files)} 张图片，开始提取人脸特征...\n")

# 提取人脸特征
faces = []
for img_path in tqdm(image_files, desc="提取人脸特征"):
    encoding = get_face_encoding(img_path)
    if encoding is not None:
        faces.append({"path": img_path, "encoding": encoding})

if not faces:
    print("❌ 没有成功提取到任何人脸特征，程序结束。")
    exit()

print(f"\n✅ 成功提取 {len(faces)} 张图片的人脸特征，开始聚类...")

# 聚类相似人脸
groups = []
for face in tqdm(faces, desc="聚类人脸"):
    matched = False
    for group in groups:
        # 计算与组内第一个人脸的相似度
        similarity = cosine_similarity(group[0]["encoding"], face["encoding"])
        if similarity > (1 - threshold):  # 转换为相似度
            group.append(face)
            matched = True
            break

    if not matched:
        groups.append([face])

# 按图片数量排序，最多的在前面
groups.sort(key=len, reverse=True)

# 保存结果
print(f"\n📂 开始保存分类结果... 共识别出 {len(groups)} 个不同的人")

# 创建统计文件
stats_file = os.path.join(output_folder, "统计信息.txt")
with open(stats_file, "w", encoding="utf-8") as f:
    f.write("人脸聚类统计信息\n")
    f.write("=" * 30 + "\n")
    f.write(f"总图片数: {len(image_files)}\n")
    f.write(f"含人脸图片: {len(faces)}\n")
    f.write(f"识别出的人数: {len(groups)}\n")
    f.write(f"未检测到人脸: {len(image_files) - len(faces)}\n\n")

    for i, group in enumerate(groups, start=1):
        f.write(f"Person_{i:03d}: {len(group)} 张图片\n")

for i, group in enumerate(groups, start=1):
    person_dir = os.path.join(output_folder, f"person_{i:03d}")
    os.makedirs(person_dir, exist_ok=True)

    print(f" Person_{i:03d}: {len(group)} 张图片")

    for j, face in enumerate(group):
        filename = os.path.basename(face["path"])
        name, ext = os.path.splitext(filename)
        dst = os.path.join(person_dir, filename)
        shutil.copy(face["path"], dst)

        # 为每张图片生成简单描述
        caption = describe_image_simple(face["path"])
        desc_file = os.path.join(person_dir, f"{name}.txt")
        with open(desc_file, "w", encoding="utf-8") as f:
            f.write(caption)

print(f"\n 完成！")
print(f"📊 统计信息:")
print(f"   - 总图片数: {len(image_files)}")
print(f"   - 含人脸图片: {len(faces)}")
print(f"   - 识别出的人数: {len(groups)}")
print(f"   - 未检测到人脸: {len(image_files) - len(faces)}")
print(f"👉 分类结果保存在: {os.path.abspath(output_folder)}")

# 显示前几个人的统计
print(f"\n 前5个人的图片数量:")
for i, group in enumerate(groups[:5], start=1):
    print(f"   Person_{i:03d}: {len(group)} 张图片")