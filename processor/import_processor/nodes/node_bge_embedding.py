import json
import sys
from pathlib import Path

from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.lm.embedding_utils import generate_embeddings
from utils.task_utils import add_running_task, add_done_task

# 向量化批次大小：每批处理 5 条切片，避免显存溢出
EMBEDDING_BATCH_SIZE = 5


@step_log("get_data")
def get_data(state):
    chunks = state.get("chunks")
    if not chunks:
        logger.error("状态中没有chunks,将从output文件中获取数据")
        md_path = state.get("md_path")
        if not md_path:
            logger.error("md_path not exist")
            raise ValueError("md_path not exist")
        md_path_obj = Path(md_path)
        json_file_path = md_path_obj.with_name(f"{md_path_obj.stem}.json")
        json_content = json_file_path.read_text(encoding="utf-8")
        chunks = json.loads(json_content)
        for chunk in chunks:
            chunk["item_name"] = state.get("item_name")
        state["chunks"] = chunks

    return chunks


@step_log("embedding_chunks")
def embedding_chunks(chunks):
    for i in range(0, len(chunks),EMBEDDING_BATCH_SIZE):
        batch_chunks = chunks[i:i+EMBEDDING_BATCH_SIZE]
        content_chunks = [ c.get("item_name") + "_" + c.get("content")  for c in batch_chunks]
        result = generate_embeddings(content_chunks)
        for index, chunk in enumerate(batch_chunks):
            chunk["dense_vector"] = result.get("dense")[index]
            chunk["sparse_vector"] = result.get("sparse")[index]


@node_log("node_bge_embedding")
def node_bge_embedding(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 向量化 (node_bge_embedding)
    为什么叫这个名字: 使用 BGE-M3 模型将文本转换为向量 (Embedding)。
    未来要实现:
    1. 加载 BGE-M3 模型。
    2. 对每个 Chunk 的文本进行 Dense (稠密) 和 Sparse (稀疏) 向量化。
    3. 准备好写入 Milvus 的数据格式。
    """

    #1.添加节点到运行时
    add_running_task(state.get("task_id"),"node_bge_embedding")
    #2.验证数据
    chunks = get_data(state)
    #3.对chunks中content做embedding向量化
    embedding_chunks(chunks)
    #4.更新状态
    # state["chunks"] = chunks
    state["embeddings_content"] = chunks
    #5.添加节点到完成时
    add_done_task(state.get("task_id"),"node_bge_embedding")

    return state


if __name__ == '__main__':

    # 构造模拟测试状态：模拟上游节点输出的chunks数据，贴合真实业务场景
    test_state = ImportGraphState({
        "task_id": "test_task_embedding_001",  # 测试任务ID
        "md_path":r"D:\dev\workspace\shopkeeper-brain\output\万用表RS-12的使用\new_万用表RS-12的使用.md",
        "item_title":"万用表RS-12",
        # "chunks": [  # 模拟带item_name的文本切片（上游商品名称识别节点产出）
        #     {
        #         "content": "这是一个测试文档的内容，用于验证向量化是否成功。",
        #         "title": "测试文档标题",
        #         "item_name": "测试项目",
        #         "file_title": "测试文件.pdf"
        #     },
        #     {
        #         "content": "这是第二个测试文档的内容，用于验证批量处理逻辑。",
        #         "title": "测试文档标题2",
        #         "item_name": "测试项目",
        #         "file_title": "测试文件.pdf"
        #     }
        # ]
    })

    # 执行本地测试
    logger.info("=== BGE-M3向量化节点本地单元测试启动 ===")
    try:
        # 调用核心节点函数
        result_state = node_bge_embedding(test_state)
        # 提取测试结果
        result_chunks = result_state.get("chunks", [])

        # 打印测试结果统计
        logger.info(f"=== 向量化节点本地测试完成 ===")
        logger.info(f"测试任务ID：{test_state.get('task_id')}")
        logger.info(f"处理切片数：{len(result_chunks)}")
        # logger.info(f"返回的结果:{result_chunks}")


    except Exception as e:
        logger.error(f"=== 向量化节点本地测试失败 ===" f"错误原因：{str(e)}", exc_info=True)
        # 新手友好提示：给出核心排查方向
        logger.warning("排查提示：请检查BGE-M3模型路径、显存是否充足、环境变量配置是否正确")