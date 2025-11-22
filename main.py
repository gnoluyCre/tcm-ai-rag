import sys


from llama_index.core.schema import MetadataMode

from config.settings import Config
from config.logging_config import setup_logging
from core.index_manager import IndexManager
from core.query_engine import QueryEngineManager


def main():
    # 初始化配置
    setup_logging()
    config = Config()
    config.setup_global_settings()

    # 初始化索引管理器
    index_manager = IndexManager(config)
    index = index_manager.get_index()

    # 初始化查询引擎
    query_manager = QueryEngineManager(index, config)

    # 交互式查询循环
    print("=== RAG 问答系统 ===")
    print("输入问题开始对话，输入 'q' 退出")
    print("-" * 40)

    while True:
        try:
            print("\n问题: ", end="", flush=True)
            user_input = sys.stdin.readline().strip()

            # 退出条件
            if user_input.lower() == 'q':
                print("再见！")
                break

            # 空输入检查
            if not user_input:
                print("输入不能为空，请重新输入")
                continue

            # 获取我们抽取出的相似度 top 5 的片段
            contexts = query_manager.retrieve(user_input)

            print('-' * 10 + 'ref' + '-' * 10)
            for i, context in enumerate(contexts):
                print('#' * 10 + f'chunk {i} start' + '#' * 10)
                content = context.node.get_content(metadata_mode=MetadataMode.LLM)
                print(content)
                print('#' * 10 + f'chunk {i} end' + '#' * 10)
            print('-' * 10 + 'ref' + '-' * 10)

            # 执行查询
            print("答案: ", end="", flush=True)
            response = query_manager.query(user_input)
            response.print_response_stream()

        except KeyboardInterrupt:
            print("\n\n程序被中断，退出！")
            break
        except Exception as e:
            print(f"\n查询过程中出错: {e}")


if __name__ == "__main__":
    main()