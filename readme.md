1. 准备语料：将你的 .txt 文件放入 data/raw/ 目录

2. 文本清洗（可选）：使用 TextCleaner.remove_english() 处理文件到 data/processed/

3. 运行系统：执行 python main.py

4. 首次运行：会自动构建索引并保存到 storage/doc_emb/

5. 后续运行：自动加载已存在的索引