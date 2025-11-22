import logging
import sys


def setup_logging():
    """配置日志系统"""
    logging.basicConfig(
        stream=sys.stdout,
        # level=logging.INFO,
        level=logging.DEBUG,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )