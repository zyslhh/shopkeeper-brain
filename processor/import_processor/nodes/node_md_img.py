import base64
import mimetypes
import re
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser

from common.config.lm_config import lm_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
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

    return md_path_obj, images_path_obj, md_content


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}

def is_supported_image(filename: Path) -> bool:
    """
    判断文件是否为MinIO支持的图片格式（后缀不区分大小写）
    :param filename: 文件名（含后缀）
    :return: 支持返回True，否则False
    """
    return Path(filename).suffix.lower() in IMAGE_EXTENSIONS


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


def step_vml_to_info(root_folder, images_content_list):
    summary_image_dict = {}
    #获取视觉大模型实例
    vml = get_llm_client(lm_config.vl_model)

    for image_name, image_path, image_content in images_content_list:
        #拿到对应图片的prompt
        prompt = load_prompt("image_summary",root_folder=root_folder,image_content=image_content)
        mime_type, encoding = mimetypes.guess_type("image.jpg")
        image_data = base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")
        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{image_data}"},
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

    #3.利用视觉大模型vml生成图片的摘要信息,返回{key:图片名,valuse:{图片地址,摘要信息}}
    summary_image_dict = step_vml_to_info(images_path_obj.stem, images_content_list)




    add_done_task(state.get("task_id"),"node_md_img")


    return state


if __name__ == "__main__":

    # 测试MD文件路径（需手动将测试文件放入对应目录）
    # test_md_name = os.path.join(r"output\hak180产品安全手册", "hak180产品安全手册.md")
    test_md_path = PROJECT_ROOT / "output" / "豹5闪充版-用户手册" / "豹5闪充版-用户手册.md"

    # 构造测试状态对象，模拟流程入参
    test_state = {
        "md_path": test_md_path,
        "task_id": "test_task_123456",
    }
    logger.info("开始本地测试 - MD图片处理全流程")
    # 执行核心处理流程
    result_state = node_md_img(test_state)
    logger.info(f"本地测试完成 - 处理结果状态：{result_state}")