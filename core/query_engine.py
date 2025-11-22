from llama_index.core import VectorStoreIndex
from llama_index.core import QueryBundle

class QueryEngineManager:
    """查询引擎管理器"""

    def __init__(self, index: VectorStoreIndex, config):
        self.index = index
        self.config = config
        self._query_engine = None

    @property
    def query_engine(self):
        """获取查询引擎（懒加载）"""
        if self._query_engine is None:
            self._query_engine = self.index.as_query_engine(
                streaming=True,
                similarity_top_k=self.config.similarity_top_k
            )
        return self._query_engine

    # @property
    # def retriever(self):
    #     """获取检索器（懒加载）"""
    #     if self._retriever is None:
    #         self._retriever = self.index.as_retriever(
    #             similarity_top_k=self.config.similarity_top_k
    #         )
    #     return self._retriever

    def query(self, question: str):
        """执行查询"""
        return self.query_engine.query(question)

    def retrieve(self, user_input: str):
        return self.query_engine.retrieve(QueryBundle(user_input))