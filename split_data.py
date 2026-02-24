import os
import random
import shutil

def random_extract_json(source_folder, target_folder, count=60):
    """
    从 source_folder 随机选取 count 个 json 文件复制到 target_folder
    """
    
    # 1. 路径检查与处理
    # 获取当前脚本所在的绝对路径，确保路径准确
    current_path = os.getcwd()
    src_path = os.path.join(current_path, source_folder)
    dst_path = os.path.join(current_path, target_folder)

    # 检查源文件夹是否存在
    if not os.path.exists(src_path):
        print(f"❌ 错误：找不到源文件夹 '{src_path}'")
        return

    # 如果目标文件夹不存在，则创建
    if not os.path.exists(dst_path):
        os.makedirs(dst_path)
        print(f"📂 已创建目标文件夹：{dst_path}")

    # 2. 获取文件列表
    # 列出源目录下的所有文件，并筛选出以 .json 结尾的文件
    all_files = os.listdir(src_path)
    json_files = [f for f in all_files if f.lower().endswith('.json')]
    total_files = len(json_files)

    print(f"ℹ️  源文件夹中共有 {total_files} 个 JSON 文件。")

    # 3. 随机抽取
    if total_files == 0:
        print("⚠️  源文件夹里没有 JSON 文件。")
        return

    if total_files < count:
        print(f"⚠️  文件数量少于 {count} 个，将复制所有 {total_files} 个文件。")
        selected_files = json_files
    else:
        # 随机不重复地抽取指定数量
        selected_files = random.sample(json_files, count)
        print(f"🎲 已随机选中 {count} 个文件。")

    # 4. 执行复制
    success_count = 0
    for file_name in selected_files:
        try:
            full_src_path = os.path.join(src_path, file_name)
            full_dst_path = os.path.join(dst_path, file_name)
            
            # 使用 copy2 保留文件的元数据（如创建时间）
            shutil.copy2(full_src_path, full_dst_path)
            success_count += 1
        except Exception as e:
            print(f"❌ 复制文件 {file_name} 失败: {e}")

    print("-" * 30)
    print(f"✅ 完成！成功复制了 {success_count} 个文件到 '{target_folder}' 文件夹。")

if __name__ == "__main__":
    # 配置文件夹名称
    SOURCE_DIR = 'json'
    TARGET_DIR = 'json_agent'
    
    random_extract_json(SOURCE_DIR, TARGET_DIR, count=60)