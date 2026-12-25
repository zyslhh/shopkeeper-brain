import sys
from typing import Any

from pymilvus import DataType

from common.config.milvus_config import milvus_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.clients.milvus_utils import get_milvus_client
from utils.task_utils import add_running_task, add_done_task

# 从配置文件读取切片集合名称，与配置解耦，便于环境切换
CHUNKS_COLLECTION_NAME = milvus_config.chunks_collection


@step_log("get_data")
def get_data(state):
    # 1. 获取数据
    embeddings_content: list[dict[str, Any]] = state.get("embeddings_content")
    # 2. 数据校验
    if not embeddings_content:
        logger.error(f"embeddings_content没有值,业务无法继续,提前终止!")
        raise ValueError(f"embeddings_content没有值,业务无法继续,提前终止!")
    # 3. 返回结果
    return embeddings_content


@step_log("creat_milvus_collection")
def creat_milvus_collection():
    milvus_client = get_milvus_client()
    if milvus_client.has_collection(CHUNKS_COLLECTION_NAME):
        logger.info(f"{CHUNKS_COLLECTION_NAME}已经存在!")
        return
    logger.info(f"{CHUNKS_COLLECTION_NAME}不存在,进行集合的创建!")
    #1.先创建schema
    schema = milvus_client.create_schema(
        auto_id=True,
        enable_dynamic_field=True,
    )
    schema.add_field(field_name="chunk_id", datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
    schema.add_field(field_name="part", datatype=DataType.INT64)
    schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

    #2.设置索引
    #设置稠密向量索引
    index_params = milvus_client.prepare_index_params()
    index_params.add_index(
        field_name="dense_vector",  # Name of the vector field to be indexed
        index_type="HNSW",  # Type of the index to create
        index_name="dense_vector_index",  # Name of the index to create
        metric_type="COSINE",  # Metric type used to measure similarity
        params={
            "M": 64,  # Maximum number of neighbors each node can connect to in the graph
            "efConstruction": 100  # Number of candidate neighbors considered for connection during index construction
        }  # Index building params
    )

    #设置系数向量索引
    index_params.add_index(
        field_name="sparse_vector",  # Name of the sparse vector field to index
        index_type="SPARSE_INVERTED_INDEX",  # Type of the index to create
        index_name="sparse_vector_index",  # Name of the index to create
        metric_type="IP",  # Metric type used for full text search
        params={"inverted_index_algo": "DAAT_MAXSCORE"},
    )

    miluvs_collection = milvus_client.create_collection(
        collection_name=CHUNKS_COLLECTION_NAME,
        schema=schema,
        index_params=index_params,
    )


@step_log("add_embedding_content_to_miluvs")
def add_embedding_content_to_miluvs(embeddings_content):
    file_title: str = embeddings_content[0].get("file_title")
    # 2. 先删除数据
    # 文档 -> 集合 -> 先删除旧的数据 -> file_title | item_name
    milvus_client = get_milvus_client()
    milvus_client.delete(
        collection_name=milvus_config.chunks_collection,
        filter=f"file_title == '{file_title}'"  # mysql where  坑1: milvus的等于 ==  坑2: 会值变成列名
    )
    # 3. 插入数据
    milvus_client.insert(
        collection_name=milvus_config.chunks_collection,
        data=embeddings_content
    )


@node_log("node_import_milvus")
def node_import_milvus(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 导入向量库 (node_import_milvus)
    为什么叫这个名字: 将处理好的向量数据写入 Milvus 数据库。
    未来要实现:
    1. 连接 Milvus。
    2. 根据 item_name 删除旧数据 (幂等性)。
    3. 批量插入新的向量数据。
    """


    #1.添加节点到运行时
    add_running_task(state.get("task_id"),"node_import_milvus")
    #2.验证数据
    embeddings_content = get_data(state)
    #3.创建milvus collection集合
    creat_milvus_collection()
    # 已存在的集合可能在服务重启或释放后处于未加载状态，删除前确保已加载。
    milvus_client = get_milvus_client()
    milvus_client.load_collection(collection_name=CHUNKS_COLLECTION_NAME)
    #4.向milvus添加数据
    add_embedding_content_to_miluvs(embeddings_content)
    #5.添加节点到完成时
    add_done_task(state.get("task_id"),"node_import_milvus")
    return state

if __name__ == '__main__':
    # --- 单元测试 ---
    # 目的：验证 Milvus 导入节点的完整流程，包括连接、创建集合、清理旧数据和插入新数据。
    import sys
    import os
    from dotenv import load_dotenv

    # 加载环境变量 (自动寻找项目根目录的 .env)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    load_dotenv(os.path.join(project_root, ".env"))

    # 构造测试数据
    dim = 1024
    test_state = {
        "task_id": "test_milvus_task",
        "item_name":"测试项目_Milvus",
        "file_title": "test.pdf",
        "embeddings_content": [
            {
                "content": "Milvus 测试文本 1",
                "title": "测试标题",
                "item_name": "测试项目_Milvus",  # 必须有 item_name，用于幂等清理
                "parent_title":"test.pdf",
                "part":1,
                "file_title": "test.pdf",
                "dense_vector": [0.1] * dim,  # 模拟 Dense Vector
                "sparse_vector": {1: 0.5, 10: 0.8}  # 模拟 Sparse Vector
            }
,
            {
                "content": "Milvus 测试文本 2",
                "title": "测试标题2",
                "item_name": "测试项目_Milvus",  # 必须有 item_name，用于幂等清理
                "parent_title": "test.pdf2",
                "part": 1,
                "file_title": "test.pdf",
                "dense_vector": [0.2] * dim,  # 模拟 Dense Vector
                "sparse_vector": {1: 0.5, 10: 0.8}  # 模拟 Sparse Vector
            }
        ]
    }

    print("正在执行 Milvus 导入节点测试...")
    try:
        # 执行节点函数
        result_state = node_import_milvus(test_state)
    except Exception as e:
        print(f"❌ 测试失败: {e}")
