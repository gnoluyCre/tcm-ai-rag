import logging
import os
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, load_index_from_storage
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter


class IndexManager:
    """索引管理器"""

    def __init__(self, config):
        self.config = config
        self._ensure_storage_dir()

    def _ensure_storage_dir(self):
        """确保存储目录存在"""
        os.makedirs(self.config.persist_dir, exist_ok=True)

    def load_documents(self):
        """加载文档"""
        return SimpleDirectoryReader(
            self.config.data_dir,
            required_exts=self.config.required_exts
        ).load_data()

    def build_index(self, documents):
        """构建索引"""
        # pipeline = IngestionPipeline(
        #     transformations=[SentenceSplitter(chunk_size=self.config.chunk_size)]
        # )
        # nodes = pipeline.run(documents=documents)
        # index = VectorStoreIndex(nodes)
        index = VectorStoreIndex.from_documents(documents, transformations=[SentenceSplitter(chunk_size=self.config.chunk_size)])

        # 持久化保存
        index.storage_context.persist(persist_dir=self.config.persist_dir)
        print("构建索引完成并已持久化")
        return index

    def load_existing_index(self):
        """加载已存在的索引"""
        storage_context = StorageContext.from_defaults(persist_dir=self.config.persist_dir)
        index = load_index_from_storage(storage_context)
        print("从磁盘重构建索引完成")
        return index

    def get_index(self):
        """获取索引（自动判断是否需要重新构建）"""
        # 检查是否已存在持久化索引
        if self._index_exists():
            print("已存在持久化索引，从磁盘读取")
            return self.load_existing_index()
        else:
            print("第一次构建索引")
            documents = self.load_documents()
            return self.build_index(documents)

    def _index_exists(self):
        """检查索引文件是否存在"""
        required_files = ['docstore.json', 'graph_store.json', 'index_store.json']
        return all(
            os.path.exists(os.path.join(self.config.persist_dir, f))
            for f in required_files
        )