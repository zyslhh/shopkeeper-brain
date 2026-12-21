"""
    该案例演示了文档按照标题进行切分
"""
import re
from pathlib import Path
from typing import Any
from common.logging.logger import logger

def split_document_by_title(md_content, file_title)->list[dict[str,Any]]:
    # 定义列表   用于接收返回的结果
    chunks :list[dict[str,Any]] = []
    # 用于存储激活的标题    标题1_标题2_标题4
    current_title :str = None
    # 用于存储正文数据的缓存区
    current_content_lines :list[str] = []
    # 用于存储孤儿数据的缓存区
    orphan_lines :list[str] = []
    # 标记位   用于标记是否是代码块
    is_code :bool = False
    # 定义一个标题栈
    heading_stack : list[str] = []
    # 用于匹配标题的正则表达式
    title_reg = re.compile(r"^#{1,6}\s.+")
    # 使用换行符对文档进行分割
    document_lines:list[str] =  md_content.splitlines()

    # 遍历md文件中的每行数据
    for line in document_lines:
        # 去除前后空格
        line_strip:str = line.strip()
        if not line_strip:
            # 跳过空行
            continue

        # 判断当前行是不是代码的起始或者结束标记
        if line_strip.startswith("```") or line_strip.startswith("~~~"):
            # 如果进入到了分支内部，说明当前行是代码的起始或者结束标记
            # 标记位取反   用于标记进入|退出代码块的两种状态
            is_code = not is_code

            if not current_title:
                orphan_lines.append(line)
            else:
                current_content_lines.append(line)
            continue

        # 判断是不是代码块中内容
        if is_code:
            if not current_title:
                orphan_lines.append(line)
            else:
                current_content_lines.append(line)
            continue

        # 判断当前行是标题还是正文
        if title_reg.match(line_strip):
            # 说明当前行是标题  执行标题的处理逻辑
            # 如果激活的标题不为空，并且正文缓冲区只能存在数据，需要对激活的标题进行结算
            if current_title and len(current_content_lines) > 0 :
                if len(orphan_lines) > 0:
                    current_content_lines = orphan_lines + current_content_lines
                    orphan_lines = []

                full_content = f"{current_title}\n" + "\n".join(current_content_lines)
                chunks.append({
                    "file_title": file_title,
                    "title": current_title,
                    "content": full_content,
                })
                current_content_lines = []
            # ~~~~~~~~~~~标题处理过程~~~~~~~~~~~~~
            # 获取标题级别
            heading_level = len(line_strip) - len(line_strip.lstrip("#"))
            while len(heading_stack) < heading_level:     #4  None None
                heading_stack.append(None)
            heading_stack = heading_stack[:heading_level]
            heading_stack[heading_level - 1] = line_strip
            current_title = "_".join([h for h in heading_stack if h])
            continue
        else:
            # 正文的处理逻辑
            if not current_title:
                orphan_lines.append(line)
            else:
                current_content_lines.append(line)
            continue


    # 等到所有循环结束之后，最后一个标题内容还没有触发结束  | 或者有孤儿数据没有触发结算，需要单独处理
    if current_title and (len(current_content_lines) > 0 or len(orphan_lines) > 0):
        if len(orphan_lines) > 0:
            current_content_lines = orphan_lines + current_content_lines
            orphan_lines = []
        full_content = f"{current_title}\n" + "\n".join(current_content_lines)
        chunks.append({
            "file_title": file_title,
            "title": current_title,
            "content": full_content,
        })
        current_content_lines = []
    elif (not current_title)  and len(orphan_lines) > 0:
        chunks.append({
            "file_title": file_title,
            "title": file_title,
            "content": "\n".join(orphan_lines),
        })
        orphan_lines = []

    logger.info(f"已经根据标题进行多级切块（极简稳健版），现有的块: {len(chunks)}")
    logger.success(chunks)
    return chunks


if __name__ == '__main__':

    md_path = r"D:\dev\workspace\shopkeeper-brain\output\test.md"
    md_path_obj = Path(md_path)
    md_content = md_path_obj.read_text(encoding="utf-8")
    file_title = md_path_obj.stem
    chunks :list[dict[str,Any]] =  split_document_by_title(md_content, file_title)