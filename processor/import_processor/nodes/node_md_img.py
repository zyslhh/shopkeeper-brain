import base64
import mimetypes
import re
from urllib.parse import quote
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from minio.deleteobjects import DeleteObject

from common.config.lm_config import lm_config
from common.config.minio_config import minio_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.clients.minio_utils import get_minio_client
from utils.lm.lm_utils import get_llm_client
from utils.load_prompt import load_prompt
from utils.path_util import PROJECT_ROOT
from utils.rate_limit_utils import apply_api_rate_limit
from utils.task_utils import add_running_task, add_done_task



@step_log("step_path_verifi_data")
def step_path_verifi_data(state: ImportGraphState):

    md_path = state.get("md_path")
    if not md_path:
        logger.error("md_path变量为空!")
        raise ValueError("md_path变量为空!")

    md_path_obj = Path(md_path)
    # 判断文件是否真的存在
    if not md_path_obj.exists():
        logger.error(f"{md_path_obj}不存在!")
        raise FileNotFoundError(f"{md_path_obj}不存在!")

    md_content = md_path_obj.read_text(encoding="utf-8")
    state['md_content'] = md_content

    images_path_obj = md_path_obj.parent / "images"
    if (not images_path_obj) or (len([images_path_obj.iterdir()]) == 0):
        logger.info(f"{md_path_obj}对应的md,没有图片内容,无需后续处理,直接跳出")
        add_done_task(state.get("task_id"), "node_md_img")
        return state

    return md_path_obj, images_path_obj, md_content


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}

def is_supported_image(filename: Path) -> bool:
    """
    判断文件是否为MinIO支持的图片格式（后缀不区分大小写）
    :param filename: 文件名（含后缀）
    :return: 支持返回True，否则False
    """
    return Path(filename).suffix.lower() in IMAGE_EXTENSIONS

def guess_type(name):
    mime_type = mimetypes.guess_type(name)[0]

    return mime_type


@step_log("step_get_images_content")
def step_get_images_content( images_path_obj, md_content):
    images_content_list = []
    for image_file_obj in images_path_obj.iterdir():
        img_name = image_file_obj.name
        # ![](images / p1_b09339aae7525f0557e94ad56ecbaf93de4b29f412948f9cef055b454093d4ed.jpg)
        # 过滤非图片格式
        if not is_supported_image(img_name):
            logger.warning(f"跳过非图片文件：{img_name}")
            continue

        rep = re.compile(r"!\[.*?\]\(.*?" + re.escape(img_name) + r".*?\)")
        search_match = rep.search(md_content)
        if not search_match:
            # 为空,真没有匹配到
            logger.warning(f"{img_name}没有被md_content引用引用,跳过,直接下一次!!")
            continue

        start = search_match.start()
        end = search_match.end()
        pre_content = md_content[max(0,start-100):start]
        next_content = md_content[end:min(end+100,len(md_content))]
        # logger.debug(f"{img_name}在md_content被引用,引用的位置:{start}:{end},截取的上文:{pre_content} , 下文:{next_content}")
        images_content_list.append((img_name,str(image_file_obj),(pre_content,next_content)))

    # logger.info(f"所有图片的上下文信息已经识别完毕,数量为:{len(images_content_list)}")
    return images_content_list

@step_log("step_vml_to_info")
def step_vml_to_info(root_folder, images_content_list):
    summary_image_dict = {}
    #获取视觉大模型实例
    vml = get_llm_client(lm_config.vl_model)

    for image_name, image_path, image_content in images_content_list:
        #拿到对应图片的prompt
        prompt = load_prompt("image_summary",root_folder=root_folder,image_content=image_content)
        image_data = base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")
        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{guess_type(image_name)};base64,{image_data}"},
                },
            ]
        )
        chains = vml | StrOutputParser()

        # 添加范围内限制
        apply_api_rate_limit()

        image_summary = chains.invoke([message])

        # 5.结果拼接到字典数据中
        summary_image_dict[image_name] = image_summary
        logger.debug(f"完成:{image_name}的视觉识别,对应的含义:{image_summary}")

    return summary_image_dict



@step_log("step_minio_upload_data")
def step_minio_upload_data(images_content_list, stem):
    """上传 Markdown 引用的图片，返回 {图片文件名: 在线地址}。"""
    image_url_dict = {}

    minio_client = get_minio_client()
    if not minio_client:
        logger.error("minio创建失败，请检查minio配置")
        raise ValueError("minio创建失败，请检查minio配置")

    #删除之前存储的相同文件夹下的图片
    list_object = minio_client.list_objects(
        bucket_name=minio_config.bucket_name,
        prefix=f"{minio_config.minio_img_dir[1:]}/{stem}",
        recursive=True
    )

    delete_obj_list = [DeleteObject(obj.object_name) for obj in list_object]

    errors = minio_client.remove_objects(
        minio_config.bucket_name,
        delete_obj_list,
    )
    for error in errors:
        print("error occurred when deleting object", error)

    #开始上传md图片
    for image_name, image_path, _ in images_content_list:
        try:
            result = minio_client.fput_object(
                bucket_name = minio_config.bucket_name,
                object_name = f"{minio_config.minio_img_dir}/{stem}/{image_name}",
                file_path = image_path,
                content_type=guess_type(image_name),
            )
            image_url =f"http://{minio_config.endpoint}/{minio_config.bucket_name}{minio_config.minio_img_dir}/{stem}/{image_name}"
            image_url_dict[image_name] = image_url
            logger.debug(f"{image_name}已经完成上传,对应的地址为:{image_url}")

        except Exception as e:
            logger.warning(f"{image_name}上传失败,跳过,继续下一张图片传递!!")


    return image_url_dict

@step_log("step_update_md_content")
def step_update_md_content(md_content, summary_image_dict, images_urls_dict):
    # new_md_content = {}
    for image_name, image_url in images_urls_dict.items():
        # ![](images / p1_b09339aae7525f0557e94ad56ecbaf93de4b29f412948f9cef055b454093d4ed.jpg)
        rep = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_name) + r".*?\)")
        #要用lambda表达式
        md_content = rep.sub(lambda _ :f"![{summary_image_dict[image_name]}]({image_url})", md_content)

    logger.debug(md_content)
    return md_content

@step_log("step_update_save_new_md")
def step_update_save_new_md(md_path_obj: Path, new_md_content):
    new_md_path = md_path_obj.with_name(f"new_{md_path_obj.stem}.md")
    new_md_path.write_text(new_md_content, encoding="utf-8")
    return new_md_path


@node_log("node_md_img")
def node_md_img(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 图片处理 (node_md_img)
    为什么叫这个名字: 处理 Markdown 中的图片资源 (Image)。
    未来要实现:
    1. 扫描 Markdown 中的图片链接。
    2. 将图片上传到 MinIO 对象存储。
    3. (可选) 调用多模态模型生成图片描述。
    4. 替换 Markdown 中的图片链接为 MinIO URL。
    """

    add_running_task(state.get("task_id"),"node_md_img")

    #1.md文件校验并得到图片文件路径对象
    md_path_obj, images_path_obj, md_content = step_path_verifi_data(state)

    #2.在md_content中找到对应的images图片，返回[(图片名字,图片地址,(上文信息,下文信息))]
    images_content_list = step_get_images_content( images_path_obj, md_content)

    #3.利用视觉大模型vml生成图片的摘要信息,返回{key:图片名,valuse:摘要信息}
    summary_image_dict = step_vml_to_info(images_path_obj.stem, images_content_list)

    #4.把图片上传到minio服务器,返回{图片名字,图片在线地址}
    images_urls_dict = step_minio_upload_data(images_content_list, md_path_obj.stem)

    #5.更新md_content内容
    new_md_content = step_update_md_content(md_content, summary_image_dict, images_urls_dict)

    state["md_content"] = new_md_content

    #6.把更新后的md_content存储为new_{md_name}.md文件
    new_md_path = step_update_save_new_md(md_path_obj, new_md_content)

    state["md_path"] = str(new_md_path)

    add_done_task(state.get("task_id"),"node_md_img")

    return state


if __name__ == "__main__":

    # 测试MD文件路径（需手动将测试文件放入对应目录）
    test_md_path = PROJECT_ROOT / "output" / "万用表RS-12的使用" / "万用表RS-12的使用.md"

    # 构造测试状态对象，模拟流程入参
    test_state = {
        "md_path": test_md_path,
        "task_id": "test_task_123456",
    }
    logger.info("开始本地测试 - MD图片处理全流程")
    # 执行核心处理流程
    result_state = node_md_img(test_state)
    logger.info(f"本地测试完成 - 处理结果状态：{result_state}")
