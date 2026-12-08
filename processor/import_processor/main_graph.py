import json

from langgraph.constants import START, END
from langgraph.graph import StateGraph

from common.logging.logger import logger
from processor.import_processor.nodes.node_bge_embedding import node_bge_embedding
from processor.import_processor.nodes.node_document_split import node_document_split
from processor.import_processor.nodes.node_entry import node_entry
from processor.import_processor.nodes.node_import_milvus import node_import_milvus
from processor.import_processor.nodes.node_item_name_recognition import node_item_name_recognition
from processor.import_processor.nodes.node_md_img import node_md_img
from processor.import_processor.nodes.node_pdf_to_md import node_pdf_to_md
from processor.import_processor.state import ImportGraphState, create_default_state

#创建graph图对象

builder = StateGraph(state_schema=ImportGraphState)

#添加节点
builder.add_node("node_entry",node_entry)
builder.add_node("node_pdf_to_md",node_pdf_to_md)
builder.add_node("node_md_img",node_md_img)
builder.add_node("node_document_split",node_document_split)
builder.add_node("node_item_name_recognition",node_item_name_recognition)
builder.add_node("node_bge_embedding",node_bge_embedding)
builder.add_node("node_import_milvus",node_import_milvus)

#添加边
builder.add_edge(START,"node_entry")

#条件边函数
def after_node_entry(state: ImportGraphState):
    if state.get("is_pdf_read_enabled"):
        return "node_pdf_to_md"
    elif state.get("is_md_read_enabled"):
        return "node_md_img"
    else:
        return END

builder.add_conditional_edges(
    "node_entry",
    after_node_entry,
    path_map={
        "node_pdf_to_md":"node_pdf_to_md",
        "node_md_img":"node_md_img",
        END:END
    }
)
builder.add_edge("node_pdf_to_md","node_md_img")
builder.add_edge("node_md_img","node_document_split")
builder.add_edge("node_document_split","node_item_name_recognition")
builder.add_edge("node_item_name_recognition","node_bge_embedding")
builder.add_edge("node_bge_embedding","node_import_milvus")
builder.add_edge("node_import_milvus",END)

kb_import_app = builder.compile()

if __name__ == "__main__":
    logger.info("===== 开始测试 =====")

    initial_state = create_default_state(local_file_path="万用表RS-12的使用.md")
    final_state = None

    # 只输出更最终的状态值（字典形式），不包含节点名称、执行日志、元数据等额外信息
    # for event in kb_import_app.stream(initial_state):
    #     for key, value in event.items():
    #         logger.info(f"节点: {key}")
    #         final_state = value

    kb_import_app.invoke(initial_state)
    # 格式化输出最终状态
    logger.info(f"最终状态: {json.dumps(final_state, indent=4, ensure_ascii=False)}")

    logger.info("图结构:")
    # uv add grandalf
    kb_import_app.get_graph().print_ascii()

    logger.info("===== 测试结束 =====")
