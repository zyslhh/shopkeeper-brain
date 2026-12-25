import json
import sys
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from pymilvus import DataType

from common.config.milvus_config import milvus_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.clients.milvus_utils import get_milvus_client
from utils.lm.embedding_utils import generate_embeddings
from utils.lm.lm_utils import get_llm_client
from utils.load_prompt import load_prompt
from utils.task_utils import add_running_task, add_done_task

# 主体识别上下文切片数：取前 K 个切片用于 LLM 识别
ITEM_NAME_CONTEXT_CHUNK_K = 5
# 主体识别上下文总字符数上限：防止上下文过长导致大模型输入超限
ITEM_NAME_CONTEXT_TOTAL_MAX_CHARS = 2000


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
        state["chunks"] = chunks

    file_title = state.get("file_title")
    if not file_title:
        file_title = state.get("parent_title")

    return chunks, file_title


@step_log("llm_to_item_name")
def llm_to_item_name(chunks, file_title):
    context = ""
    for chunk in chunks[:ITEM_NAME_CONTEXT_CHUNK_K]:
        context += f"标题是：{chunk.get("parent_title")}，内容是：{chunk.get("content")} \n"
    logger.info(f"context:{context}")
    context = context[:ITEM_NAME_CONTEXT_TOTAL_MAX_CHARS]
    prompt = load_prompt("item_name_recognition",file_title=file_title,context=context)

    llm = get_llm_client()
    chains = llm | StrOutputParser()
    item_name = chains.invoke([prompt])
    logger.debug(f"商品名称是:{item_name}")
    # 4.判断item_name是否获取成功
    if not item_name:
        item_name = file_title
        logger.warning(f"没有识别出item_name,使用file_title赋值:{item_name}")
    return item_name


@step_log("creat_milvus_collection")
def creat_milvus_collection(item_name, file_title):
    milvus_client = get_milvus_client()
    #判断集合是否已存在
    if milvus_client.has_collection(milvus_config.item_name_collection):
        logger.info(f"{milvus_config.item_name_collection}已经存在,可以直接使用!")
        return

    logger.info(f"{milvus_config.item_name_collection}不存在,进行集合的创建!")
    #1.先创建schema
    schema = milvus_client.create_schema(
        auto_id=True,
        enable_dynamic_field=True,
    )
    schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=512)
    #稠密向量
    schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
    #稀疏向量
    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

    #设置索引
    index_params = milvus_client.prepare_index_params()
    index_params.add_index(
        field_name="dense_vector",
        index_type="HNSW",
        index_name="dense_vector_index",
        params={
            "M": 64,  # 相邻最大的节点数量
            "efConstruction": 100  # 候选的节点数量
        },
        metric_type="COSINE"
    )
    index_params.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",
        index_name="sparse_vector_index",
        params={"inverted_index_algo": "DAAT_MAXSCORE"},  # 跳过低分! 计算高分数据集!!
        metric_type="IP"  # 稀疏推荐 IP[关心关键词命中,也会考虑向量的相似度] / BM25 [只关注关键字的命中]-> milvus 3.0
    )
    milvus_client.create_collection(
        collection_name=milvus_config.item_name_collection,
        schema=schema,
        index_params=index_params
    )


@step_log("add_item_name_to_milvus")
def add_item_name_to_milvus(item_name, file_title):

    milvus_client = get_milvus_client()
    milvus_client.delete(
        collection_name=milvus_config.item_name_collection,
        filter=f"file_title == '{file_title}'"  # mysql where  坑1: milvus的等于 ==  坑2: 会值变成列名
    )

    result = generate_embeddings([item_name])
    dense_vector = result['dense'][0]
    sparse_vector = result['sparse'][0]
    data = [
        {
            "file_title": file_title,
            "item_name": item_name,
            "dense_vector": dense_vector,
            "sparse_vector": sparse_vector,
        }
    ]

    res = milvus_client.insert(
        collection_name=milvus_config.item_name_collection,
        data=data
    )


@node_log("node_item_name_recognition")
def node_item_name_recognition(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 主体识别 (node_item_name_recognition)
    为什么叫这个名字: 识别文档核心描述的物品/商品名称 (Item Name)。
    未来要实现:
    1. 取文档前几段内容。
    2. 调用 LLM 识别这篇文档讲的是什么东西 (如: "Fluke 17B+ 万用表")。
    3. 存入 state["item_name"] 用于后续数据幂等性清理。
    """


    #1.添加节点倒运行时
    add_running_task(state.get("task_id"), "node_item_name_recognition")
    #2.数据验证
    chunks, file_title = get_data(state)

    #3.利用大模型生成主题名称-item_name 需要数据：content，file_title
    item_name = llm_to_item_name(chunks,file_title)

    #4回填数据
    for chunk in chunks:
        chunk["item_name"] = item_name

    #5.创建milvus collection集合
    creat_milvus_collection(item_name, file_title)

    #6.添加主题名称 collection到milvus
    add_item_name_to_milvus(item_name, file_title)

    #7.更新状态
    state["item_name"] = item_name
    #8.添加节点到完成时
    add_done_task(state.get("task_id"), "node_item_name_recognition")
    return state



# ===================== 本地测试方法（直接运行调试，无需启动LangGraph） =====================
def test_node_item_name_recognition():
    logger.info("=== 开始执行商品名称识别节点本地测试 ===")
    mock_state = ImportGraphState({
        "task_id": "test_task_123456",  # 测试任务ID
        "file_title": "万用表RS-12的使用",  # 模拟文件标题
        # "file_name": "华为Mate60Pro说明书.pdf",  # 模拟原始文件名（兜底用）
        "md_path":r"D:\dev\workspace\shopkeeper-brain\output\万用表RS-12的使用\new_万用表RS-12的使用.md",
        # 模拟文本切片列表（上游切片节点产出，含title/content字段）
        # "chunks": [
        #     {
        #         "title": "产品简介",
        #         "parent_title":"产品简介",
        #         "content": "华为Mate60 Pro是华为公司2023年发布的旗舰智能手机，搭载麒麟9000S芯片，支持卫星通话功能，屏幕尺寸6.82英寸，分辨率2700×1224。"
        #     },
        #     {
        #         "title": "拍照功能",
        #         "parent_title": "拍照功能",
        #         "content": "华为Mate60 Pro后置5000万像素超光变摄像头+1200万像素超广角摄像头+4800万像素长焦摄像头，支持5倍光学变焦，100倍数字变焦。"
        #     },
        #     {
        #         "title": "电池参数",
        #         "parent_title": "电池参数",
        #         "content": "电池容量5000mAh，支持88W有线超级快充，50W无线超级快充，反向无线充电功能。"
        #     }
        # ]
    })

    # 2. 调用商品名称识别核心节点
    result_state = node_item_name_recognition(mock_state)

    # 3. 打印测试结果（调试用）
    # logger.info("=== 商品名称识别节点本地测试完成 ===")
    # logger.info(f"测试任务ID：{result_state.get('task_id')}")
    # logger.info(f"最终识别商品名称：{result_state.get('item_name')}")
    # logger.info(f"切片数量：{len(result_state.get('chunks', []))}")
    # logger.info(f"第一个切片商品名称：{result_state.get('chunks', [{}])[0].get('item_name')}")

    # # 4. 验证Milvus存储（可选）
    # milvus_client = get_milvus_client()
    # collection_name = os.environ.get("ITEM_NAME_COLLECTION")
    # if milvus_client and collection_name:
    #     milvus_client.load_collection(collection_name)
    #     # 检索测试结果
    #     item_name = result_state.get('item_name')
    #     safe_name = escape_milvus_string(item_name)
    #     res = milvus_client.query(
    #         collection_name=collection_name,
    #         filter=f'item_name=="{safe_name}"',
    #         output_fields=["file_title", "item_name"]
    #     )
    #     logger.info(f"Milvus中检索到的数据：{res}")


# 测试方法运行入口：直接执行该文件即可触发测试
if __name__ == "__main__":
    # 执行本地测试
    test_node_item_name_recognition()