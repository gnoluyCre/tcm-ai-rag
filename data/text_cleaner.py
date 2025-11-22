import re


class TextCleaner:
    """文本清洗工具类"""

    @staticmethod
    def remove_english(input_file: str, output_file: str) -> bool:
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
            return True

        except Exception as e:
            print(f"处理出错：{str(e)}")
            return False


# 使用示例
if __name__ == "__main__":
    # remove_english('./data/raw/demo-2.txt', './data/processed/demo-2-1.txt')
    pass