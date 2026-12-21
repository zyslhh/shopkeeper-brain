import json
import re
import sys
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.path_util import PROJECT_ROOT
from utils.task_utils import add_running_task, add_done_task

# ====================== 全局配置（可根据模型调整）======================
# 文本切块最大长度：单个文本块最多包含 1000 字符（防止过长导致向量失真）
CHUNK_MAX_SIZE = 1000
# 文本切块基准长度：单个文本块理想大小为 600 字符（兼顾语义完整性 + 检索精度）
CHUNK_SIZE = 600
# 文本块重叠长度：相邻块之间重叠 20 字符，保证语义不被切断、上下文连贯
CHUNK_OVERLAP = 50
# 最小碎片阈值：低于这个长度判定为短碎片，需要尝试合并
CHUNK_MIN = 400

@step_log("get_veri_data")
def get_veri_data(state: ImportGraphState):
    md_path = state.get("md_path")
    if not md_path:
        logger.error("md文件不存在，终止！！！")
        raise ValueError("md文件不存在，终止！！！")

    md_path_obj = Path(md_path)
    if not md_path_obj.is_file():
        logger.error("md_path不是一个文件，终止！！！")
        raise ValueError("md_path不是一个文件，终止！！！")
    md_content = md_path_obj.read_text(encoding="utf-8").replace("\n\n", "\n").replace("br", "\n")
    file_title = state.get("file_title")

    return md_content, file_title, md_path_obj

@step_log("split_document_by_title")
def split_document_by_title(md_content, file_title):
    # 定义切分后返回的列表
    chunks :list[dict[str,Any]] = []
    # 标题
    current_title:str = None
    #正文
    current_content_lines:list[str] = []
    #孤儿数据
    orphan_lines:list[str] = []
    # 是否在代码块中
    is_code:bool = False
    # 定义一个标题栈
    heading_stack:list[str] = []
    # 用于匹配title的正则
    title_reg = re.compile(r"^#{1,6}\s.+")


    document_lines = md_content.splitlines()
    for line in document_lines:
        line_strip = line.strip()
        if not line_strip:
            # 跳过空行
            continue
        #先处理代码块，避免代码块中#对标题识别产生扰乱
        if line_strip.startswith("~~~") or line_strip.startswith("```"):
            is_code = not is_code
            if not current_title:
                orphan_lines.append(line_strip)
            else:
                current_content_lines.append(line_strip)

        if is_code:
            if not current_title:
                orphan_lines.append(line_strip)
            else:
                current_content_lines.append(line_strip)

        if title_reg.match(line_strip):
            #如果有title并且正文不为空, 需要结算chunk
            if current_title and len(current_content_lines) > 0:

                if len(orphan_lines) > 0:
                    current_content_lines = orphan_lines + current_content_lines
                    orphan_lines = []

                full_content =f"{current_title}\n" + "\n".join(current_content_lines)
                chunks.append({
                    "file_title":file_title,
                    "title":current_title,
                    "content":full_content,
                })
                current_content_lines = []

            #标题级别
            heading_level = len(line_strip) - len(line_strip.lstrip("#"))

            #标题队列处理
            while len(heading_stack) < heading_level:
                heading_stack.append(None)
            heading_stack = heading_stack[:heading_level]
            heading_stack[heading_level - 1] = line_strip
            current_title = "_".join([title for title in heading_stack if title])
            continue

        else:
            #正文的处理逻辑
            if not current_title:
                orphan_lines.append(line_strip)
            else:
                current_content_lines.append(line_strip)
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
    elif not current_title and len(orphan_lines) > 0:
        chunks.append({
            "file_title": file_title,
            "title": file_title,
            "content": "\n".join(orphan_lines),
        })
        orphan_lines = []

    logger.info(f"已经根据标题进行多级切块（极简稳健版），现有的块: {len(chunks)}")
    logger.success(chunks)
    return chunks

@step_log("_split_chunk_content")
def _split_chunk_content(chunk):
    sub_chunks:list[dict[str,Any]] = []
    content = chunk.get("content")
    prefix = chunk.get("title") + "\n"
    deal_content = content[len(prefix):]
    spliter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " "]
    )
    for index, text in enumerate(spliter.split_text(deal_content),start=1):
        sub_chunks.append({
            "file_title":chunk.get("file_title"),
            "parent_title": chunk.get("title"),
            "title": f"{chunk.get("title")}_{index}",
            "part": index,
            "content": prefix + text
        })

    return sub_chunks

@step_log("_merge_chunk_content")
def _merge_chunk_content(refine_chunks):
    merge_refine_chunks = []
    base_chunk:dict[str,Any] = None
    for next_chunk in refine_chunks:
        if not base_chunk:
            base_chunk = next_chunk
            continue
        is_too_long = len(base_chunk.get("content")) > CHUNK_MIN
        if not is_too_long:
            is_same_parent_title = base_chunk.get("parent_title") and base_chunk.get("parent_title") == next_chunk.get("parent_title")
            if is_same_parent_title:
                parent_title = base_chunk.get("parent_title")
                base_content = base_chunk.get("content")
                next_deal_content  = next_chunk.get("content")[len(parent_title + "\n"):]
                is_too_merge_long = len(base_content + next_deal_content) > CHUNK_MAX_SIZE
                if not is_too_merge_long:
                    #合并
                    base_chunk["content"] = base_content + "\n" + next_deal_content
                else:
                    #不合并
                    merge_refine_chunks.append(base_chunk)
                    base_chunk = next_chunk
            else:
                # 不合并
                merge_refine_chunks.append(base_chunk)
                base_chunk = next_chunk
        else:
            # 不合并
            merge_refine_chunks.append(base_chunk)
            base_chunk = next_chunk

    if base_chunk:
        merge_refine_chunks.append(base_chunk)

    logger.info(f"完成小于400的chunk的合并,合并后的数量:{len(merge_refine_chunks)}")
    return merge_refine_chunks

@step_log("refine_split_and_merge_chunks")
def refine_split_and_merge_chunks(chunks):
    refine_chunks:list[dict[str,Any]] = []
    #先进行长内容切分
    for chunk in chunks:
        if len(chunk.get("content")) > CHUNK_MAX_SIZE:
            new_chunks = _split_chunk_content(chunk)
            refine_chunks.extend(new_chunks)
        else:
            refine_chunks.append(chunk)
    logger.info(f"chunks经过超长以后向短切割处理! 切割后的数量:{len(refine_chunks)}")

    #合并短内容
    refine_chunks = _merge_chunk_content(refine_chunks)

    return refine_chunks

@node_log("node_document_split")
def node_document_split(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 文档切分 (node_document_split)
    为什么叫这个名字: 将长文档切分成小的 Chunks (切片) 以便检索。
    未来要实现:
    1. 基于 Markdown 标题层级进行递归切分。
    2. 对过长的段落进行二次切分。
    3. 生成包含 Metadata (标题路径) 的 Chunk 列表。
    """

    add_running_task(state.get("task_id"),"node_document_split")

    #1.读取文档并校验数据, 返回md路径
    md_content, file_title, md_path_obj = get_veri_data(state)

    #2.按照标题进行文档初步切分
    chunks = split_document_by_title(md_content, file_title)

    #3.精细化切分（切+和）
    chunks = refine_split_and_merge_chunks(chunks)

    #4.补充元数据
    for chunk in chunks:
        if not chunk.get("parent_title"):
            chunk["parent_title"] = chunk.get("title")
        if not chunk.get("part"):
            chunk["part"] = 1

    #4.把切分好的chunks存入磁盘chunks->json->文件
    json_path_obj = md_path_obj.with_name(f"{md_path_obj.stem}.json")

    data=json.dumps(chunks, ensure_ascii=False, indent=4)

    json_path_obj.write_text(data, encoding="utf-8")

    logger.info(f"完成chunks数据的备份,备份位置:{str(json_path_obj)}")

    #5.更新chunks状态
    state["chunks"] = chunks


    add_done_task(state.get("task_id"),"node_document_split")

    return state



if __name__ == '__main__':
    logger.info(">> 开始运行当前节点：node_document_split（文档切分）")
    test_md_path = Path(PROJECT_ROOT / "output" / "万用表RS-12的使用" / "new_万用表RS-12的使用.md")

    # 构造测试状态对象，模拟流程入参
    test_state = {
        "md_path": str(test_md_path),
        "task_id": "test_task_123456",
        "md_content": test_md_path.read_text(encoding="utf-8"),
        "file_title": "万用表RS-12的使用",
    }
    final_state = node_document_split(test_state)
    # final_chunks = final_state.get("chunks", [])
    # logger.info(f"✅ 测试成功：最终生成{len(final_chunks)}个有效Chunk{final_chunks}")