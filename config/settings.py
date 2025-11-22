import os
from llama_index.core import Settings
from llama_index.llms.dashscope import DashScope, DashScopeGenerationModels
from llama_index.embeddings.dashscope import DashScopeEmbedding, DashScopeTextEmbeddingModels


class Config:
    """配置管理类"""

    def __init__(self):
        self.data_dir = "./data/processed"
        # index持久化目录
        self.persist_dir = "./storage/doc_emb"
        self.required_exts = [".txt"]
        self.chunk_size = 256
        self.similarity_top_k = 5

    def setup_global_settings(self):
        """设置全局模型配置"""
        # llama_index全局配置
        Settings.llm = DashScope(
            model_name=DashScopeGenerationModels.QWEN_MAX,
            api_key=os.getenv("DASHSCOPE_API_KEY")
        )
        Settings.embed_model = DashScopeEmbedding(
            model_name=DashScopeTextEmbeddingModels.TEXT_EMBEDDING_V1
        )