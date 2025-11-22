import re
import sys

from llama_index.core.ingestion import IngestionPipeline


def remove_english(input_file, output_file):
    """
    去除文件中所有英文字符并生成新文件
    :param input_file: 输入文件路径
    :param output_file: 输出文件路径
    """
    try:
        with open(input_file, 'r', encoding='utf-8') as f_in:
            content = f_in.read()

        # 使用正则表达式移除所有英文字母
        filtered_content = re.sub('[A-Za-z/]', '', content)

        with open(output_file, 'w', encoding='utf-8') as f_out:
            f_out.write(filtered_content)

        print(f"处理完成，已生成新文件：{output_file}")

    except Exception as e:
        print(f"处理出错：{str(e)}")

# 使用示例
# remove_english('./data/demo-2.txt', './data/demo-2-1.txt')

import logging
import os
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex, StorageContext, load_index_from_storage
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.dashscope import DashScope, DashScopeGenerationModels
from llama_index.embeddings.dashscope import DashScopeEmbedding, DashScopeTextEmbeddingModels

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
# llama_index全局配置 https://developers.llamaindex.ai/python/framework/module_guides/supporting_modules/settings
Settings.llm = DashScope(model_name=DashScopeGenerationModels.QWEN_MAX,api_key=os.getenv("DASHSCOPE_API_KEY"))
Settings.embed_model = DashScopeEmbedding(model_name=DashScopeTextEmbeddingModels.TEXT_EMBEDDING_V1)

# 文档加载器 SimpleDirectoryReader https://developers.llamaindex.ai/python/framework/module_guides/loading/documents_and_nodes/usage_documents#defining-documents
documents = SimpleDirectoryReader("./data", required_exts=[".txt"]).load_data()

# 将切分后的片段转化为embedding向量建立向量索引 indexing https://developers.llamaindex.ai/python/framework/module_guides/indexing/
pipeline = IngestionPipeline(
    transformations=[
        SentenceSplitter(chunk_size=256)
    ]
)
nodes = pipeline.run(documents=documents)
index = VectorStoreIndex(nodes)
print("构建索引完成")

# 向量持久化到磁盘
index.storage_context.persist(persist_dir='./doc_emb')

# 从存储文件中读取embedding向量和向量索引
storage_context = StorageContext.from_defaults(persist_dir="./doc_emb")

# 根据存储的embedding向量和向量索引重新构建检索索引
index = load_index_from_storage(storage_context)
print("从磁盘重构建索引完成")
# 构建查询引擎 https://developers.llamaindex.ai/python/framework/module_guides/deploying/query_engine
query_engine = index.as_query_engine(streaming=True, similarity_top_k=5)

# 生成答案
while True:
    user_input_question = sys.stdin.readline().strip()
    # 空输入检查
    if not user_input_question:
        print("输入不能为空，请重新输入（或输入 'q' 退出）")
        continue
    if user_input_question == "q":
        print("Quit!")
        break
    response = query_engine.query(user_input_question)
    response.print_response_stream()










