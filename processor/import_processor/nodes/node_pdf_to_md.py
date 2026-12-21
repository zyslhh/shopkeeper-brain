import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fitz
import requests

from common.config.mineru_config import mineru_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState, create_default_state
from utils.path_util import PROJECT_ROOT
from utils.task_utils import add_running_task, add_done_task

# MinerU 单次请求最多处理 200 页，超过需要切分
MAX_PAGES_PER_PART = 200
# 分片并行提交 MinerU 的最大并发数
MAX_PARALLEL_WORKERS = 4
# 单份分片轮询解析结果的超时时间(秒)，200页VLM解析耗时较长
POLL_TIMEOUT = 1800


@step_log("step_inspection_path")
def step_inspection_path(state: ImportGraphState):
    pdf_path = state["pdf_path"]
    local_dir = state["local_dir"]

    if not pdf_path:
        logger.warning("pdf_path为空，流程退出")
        raise RuntimeError("pdf_path为空，流程退出")

    if not local_dir:
        # 输出警告日志
        logger.warning("没有传入local_dir地址,给与默认值!")
        local_dir = PROJECT_ROOT / "output"  # Path
        state["local_dir"] = str(local_dir)

    pdf_path_obj = Path(pdf_path)
    local_dir_obj = Path(local_dir)
    if not pdf_path_obj.is_file():
        logger.warning("pdf_path不是一个文件，请传入正确的文件")
        raise RuntimeError("pdf_path不是一个文件，请传入正确的文件")

    if not local_dir_obj.is_dir():
        logger.warning(f"local_dir:{local_dir_obj}不存在，或者不是文件夹,我们主动创建!")
        local_dir_obj.mkdir(parents=True, exist_ok=True)

    return pdf_path_obj, local_dir_obj


@step_log("step_split_pdf")
def step_split_pdf(pdf_path_obj: Path, local_dir_obj: Path, max_pages: int = MAX_PAGES_PER_PART) -> list[Path]:
    """
    按 max_pages 页切分 PDF。

    :return: 分片 PDF 路径列表（按页顺序）；未超过 max_pages 时直接返回原文件，保持单文件逻辑不变。
    """
    with fitz.open(pdf_path_obj) as source_doc:
        total_pages = source_doc.page_count
        if total_pages <= 0:
            logger.error(f"pdf:{pdf_path_obj}没有可解析的页面!")
            raise RuntimeError(f"pdf:{pdf_path_obj}没有可解析的页面!")

        if total_pages <= max_pages:
            logger.info(f"pdf共{total_pages}页,未超过{max_pages}页,无需切分")
            return [pdf_path_obj]

        parts_dir_obj = local_dir_obj / f"{pdf_path_obj.stem}_parts"
        parts_dir_obj.mkdir(parents=True, exist_ok=True)

        part_pdf_path_obj_list: list[Path] = []
        part_index = 0
        for start_page in range(0, total_pages, max_pages):
            part_index += 1
            end_page = min(start_page + max_pages - 1, total_pages - 1)
            part_pdf_path_obj = parts_dir_obj / f"{pdf_path_obj.stem}_part_{part_index:03d}.pdf"

            with fitz.open() as part_doc:
                part_doc.insert_pdf(source_doc, from_page=start_page, to_page=end_page)
                part_doc.save(str(part_pdf_path_obj))

            part_pdf_path_obj_list.append(part_pdf_path_obj)
            logger.info(f"切分第{part_index}份: 第{start_page + 1}-{end_page + 1}页 -> {part_pdf_path_obj}")

    logger.info(f"pdf共{total_pages}页,切分为{len(part_pdf_path_obj_list)}份")
    return part_pdf_path_obj_list


@step_log("step_minerU_parsing")
def step_minerU_parsing(pdf_path_obj, poll_timeout: int = POLL_TIMEOUT):
    token = mineru_config.api_key
    base_url = mineru_config.base_url
    if not token:
        logger.warning("请配置minerU api_key")
        raise RuntimeError("请配置minerU api_key")
    if not base_url:
        logger.warning("请配置minerU base_url")
        raise RuntimeError("请配置minerU base_url")

    # 1.申请上传文件地址
    url = f"{base_url}/file-urls/batch"
    header = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}"
    }
    data = {
        "files": [
            {"name": pdf_path_obj.name, "data_id": pdf_path_obj.stem}
        ],
        "model_version": "vlm"
    }
    response = requests.post(url=url, headers=header, json=data, timeout=60)
    if response.status_code != 200:
        raise RuntimeError(f"申请上传地址失败,返回状态码为:{response.status_code},请检查minerU配置!")

    response_dict = response.json()
    if response_dict.get("code") != 0:
        raise RuntimeError(f"申请地址业务失败!错误码:{response_dict.get('code')},失败信息:{response_dict.get('msg')}")

    batch_id = response_dict["data"]["batch_id"]
    file_upload_urls = response_dict["data"]["file_urls"]

    if not file_upload_urls:
        logger.error(f"没有申请到上传地址")
        raise RuntimeError(
            f"没有申请到上传地址")
    if not batch_id:
        logger.error(f"没有批量操作标识")
        raise RuntimeError(
            f"没有批量操作标识")

    file_upload_url = file_upload_urls[0]
    logger.info(f">>>申请地址成功{file_upload_url}>>>")

    # 2.上传文件
    pdf_upload_data = pdf_path_obj.read_bytes()
    # 避免科学上网请求不成功
    with requests.Session() as session:
        session.trust_env = False
        upload_response = session.put(file_upload_url, data=pdf_upload_data)
        upload_response_code = upload_response.status_code
        if upload_response_code != 200:
            logger.error(f"上传文件失败,返回状态码为:{upload_response_code},请检查minerU配置!")
            raise RuntimeError(f"上传文件失败,返回状态码为:{upload_response_code},请检查minerU配置!")

        logger.info(f">>>向{file_upload_url}上传{pdf_path_obj}成功>>>")

    # 3.轮询获取解析结果

    poll_url = f"{base_url}/extract-results/batch/{batch_id}"
    timeout = poll_timeout
    interval_time = 3
    start_time = time.time()
    while True:
        # 超时退出循环
        if time.time() - start_time > timeout:
            logger.error(f"轮询超时,请检查minerU配置!")
            raise TimeoutError(f"轮询超时,请检查minerU配置!")
        # 请求失败重试
        try:
            result_response = requests.get(poll_url, headers=header)
        except Exception:
            logger.warning(f"请求出现异常!可以稍后重试!!")
            time.sleep(interval_time)
            continue

        result_response_code = result_response.status_code

        if result_response_code != 200:
            if 500 <= result_response_code <= 600:
                # 如果是服务器报错  给机会继续重试
                logger.warning(f"可有修复的网络异常,状态码为:{result_response_code}")
                time.sleep(interval_time)
                continue

        result_response_dict = result_response.json()
        result_response_dict_code = result_response_dict.get("code")
        result_response_dict_msg = result_response_dict.get("msg")

        if result_response_dict_code != 0:
            logger.error(f"轮询业务异常,错误码:{result_response_dict_code},失败信息:{result_response_dict_msg}")
            raise RuntimeError(f"轮询业务异常,错误码:{result_response_dict_code},失败信息:{result_response_dict_msg}")

        extract_result = result_response_dict["data"]["extract_result"][0]
        extract_result_state = extract_result["state"]
        extract_result_err_msg = extract_result["err_msg"]

        if extract_result_state == "failed":
            logger.error(f"已经完成了解析,但是失败了!!失败信息:{extract_result_err_msg}")
            raise RuntimeError(f"已经完成了解析,但是失败了!!失败信息:{extract_result_err_msg}")
        elif extract_result_state == "done":
            extract_result_url = extract_result["full_zip_url"]
            if not extract_result_url:
                logger.error(f"已经完成了解析,但是zip地址为空!!")
                raise RuntimeError(f"已经完成了解析,但是zip地址为空!!")
                # 5. 返回压缩地址即可
            logger.info(f">>>获取mineru服务器的解析结果：{extract_result_url}>>>")
            return extract_result_url

        else:
            logger.warning(f"解析正在进行中,状态:{extract_result_state}!")
            time.sleep(interval_time)
            continue


@step_log("step_download_md")
def step_download_md(zip_url, local_dir_obj, stem):
    response = requests.get(zip_url, timeout=60)
    if response.status_code != 200:
        logger.error(f"从{zip_url}下载文件失败!")
        raise RuntimeError(f"从{zip_url}下载文件失败!")
    # 拼接解压路径
    md_zip_path_obj = local_dir_obj / f"{stem}.zip"

    # 写入解压文件
    md_zip_path_obj.write_bytes(response.content)

    # 解压文件 #1.解压目录
    extract_path_obj = local_dir_obj / stem

    # 如果存在，删除
    if extract_path_obj.exists():
        shutil.rmtree(extract_path_obj)

    # 创建新的解压目录
    extract_path_obj.mkdir(parents=True, exist_ok=True)

    # 解压 ZIP 包到目标目录
    # 参数1: 压缩文件
    # 参数2: 解压到哪文件夹
    shutil.unpack_archive(md_zip_path_obj, extract_path_obj)

    # ---------------------- 4. 按优先级选择 MD 文件 ----------------------
    md_file_list = list(extract_path_obj.rglob("*.md"))

    # 没有找到 MD 文件则抛出异常
    if not md_file_list:
        logger.error(f"文件解压失败,在:{extract_path_obj}没有任何md文件!")
        raise RuntimeError(f"文件解压失败,在:{extract_path_obj}没有任何md文件!")

    # 优先级 1：找和 PDF 同名的 MD（最标准）
    for md_file_obj in md_file_list:
        if md_file_obj.stem == stem:
            logger.info(f"文件{md_file_obj}解压成功")
            return md_file_obj

    # 优先级 2：找不到同名，找 full.md（MinerU 默认完整导出文件）
    target_md_obj: Path = None
    for md_file_obj in md_file_list:
        if md_file_obj.name.lower() == "full.md":
            target_md_obj = md_file_obj
            logger.info(f"文件解压成功,但是名字是full.md,后续需要重命名")
            break


    # 再找不到，默认第一个.md文件
    if not target_md_obj:
        target_md_obj = md_file_list[0]

    final_md_path_obj = target_md_obj.rename(target_md_obj.with_name(f"{stem}.md"))
    logger.info(f"文件{final_md_path_obj}解压成功")
    return final_md_path_obj


@step_log("step_parse_parts_parallel")
def step_parse_parts_parallel(
        part_pdf_path_obj_list: list[Path],
        local_dir_obj: Path,
        max_workers: int = MAX_PARALLEL_WORKERS
) -> list[Path]:
    """
    并行把每份分片 PDF 交给 MinerU 解析，等待全部分片完成。

    :return: 与入参顺序一致的 md 路径列表。
    """
    if not part_pdf_path_obj_list:
        logger.error("没有可解析的pdf分片!")
        raise RuntimeError("没有可解析的pdf分片!")

    if len(part_pdf_path_obj_list) == 1:
        pdf_path_obj = part_pdf_path_obj_list[0]
        zip_url = step_minerU_parsing(pdf_path_obj)
        return [step_download_md(zip_url, local_dir_obj, stem=pdf_path_obj.stem)]

    def _parse_one(part_pdf_path_obj: Path) -> Path:
        zip_url = step_minerU_parsing(part_pdf_path_obj)
        return step_download_md(zip_url, local_dir_obj, stem=part_pdf_path_obj.stem)

    workers = min(max_workers, len(part_pdf_path_obj_list))
    logger.info(f"共{len(part_pdf_path_obj_list)}份分片,使用{workers}个线程并行提交MinerU")

    part_md_path_obj_list: list[Path | None] = [None] * len(part_pdf_path_obj_list)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_index_map = {
            executor.submit(_parse_one, part_pdf_path_obj): index
            for index, part_pdf_path_obj in enumerate(part_pdf_path_obj_list)
        }
        for future in as_completed(future_index_map):
            index = future_index_map[future]
            try:
                part_md_path_obj_list[index] = future.result()
            except Exception as e:
                logger.error(f"第{index + 1}份分片解析失败: {e}")
                raise
            logger.info(f"第{index + 1}份分片解析完成: {part_md_path_obj_list[index]}")

    # 按分片顺序返回，保证合并后的内容顺序与原文一致
    return part_md_path_obj_list


def step_merge_md(part_md_path_obj_list: list[Path], final_md_path_obj: Path) -> Path:
    """
    按分片顺序合并 md，并把各分片图片统一复制到最终目录后修正引用路径。
    """
    if not part_md_path_obj_list:
        logger.error("没有可合并的md文件!")
        raise RuntimeError("没有可合并的md文件!")

    # 单份(未切分)时无需合并，直接复用原文件
    if len(part_md_path_obj_list) == 1:
        return part_md_path_obj_list[0]

    final_md_path_obj.parent.mkdir(parents=True, exist_ok=True)
    final_images_dir_obj = final_md_path_obj.parent / "images"

    merged_content_list: list[str] = []
    for index, part_md_path_obj in enumerate(part_md_path_obj_list, start=1):
        content = part_md_path_obj.read_text(encoding="utf-8")
        content = _merge_part_images(index, part_md_path_obj.parent, final_images_dir_obj, content)
        merged_content_list.append(content.strip())

    final_md_path_obj.write_text("\n\n".join(merged_content_list) + "\n", encoding="utf-8")
    logger.info(f"{len(part_md_path_obj_list)}份分片md已合并到: {final_md_path_obj}")
    return final_md_path_obj


def _merge_part_images(part_index: int, part_dir_obj: Path, final_images_dir_obj: Path, content: str) -> str:
    """
    把分片解压目录下的 images 复制到最终目录，并给文件名加 p{分片序号}_ 前缀避免冲突，
    同步修正 md 中的图片引用。
    """
    part_images_dir_obj = part_dir_obj / "images"
    if not part_images_dir_obj.is_dir():
        return content

    final_images_dir_obj.mkdir(parents=True, exist_ok=True)
    name_prefix = f"p{part_index}_"
    for image_path_obj in part_images_dir_obj.iterdir():
        if image_path_obj.is_file():
            shutil.copy2(image_path_obj, final_images_dir_obj / f"{name_prefix}{image_path_obj.name}")

    return content.replace("images/", f"images/{name_prefix}")


@node_log("node_pdf_to_md")
def node_pdf_to_md(state: ImportGraphState) -> ImportGraphState:
    """
    节点: PDF转Markdown (node_pdf_to_md)
    为什么叫这个名字: 核心任务是将 PDF 非结构化数据转换为 Markdown 结构化数据。
    处理流程:
    1. 校验 pdf_path。
    2. MinerU 单次最多处理 200 页，超过则按 200 页切分。
    3. 分片并行提交 MinerU 解析，等待全部完成。
    4. 按页顺序合并 md（含图片资源），保存到 state["md_path"]。
    """

    task_id = state["task_id"]
    add_running_task(task_id, "node_pdf_to_md")

    # 1.校验pdf_path
    pdf_path_obj, local_dir_obj = step_inspection_path(state)

    # 2.超过200页时切分，未超过直接返回原文件
    part_pdf_path_obj_list = step_split_pdf(pdf_path_obj, local_dir_obj)

    # 3.并行解析，等所有分片完成
    part_md_path_obj_list = step_parse_parts_parallel(part_pdf_path_obj_list, local_dir_obj)

    # 4.按顺序合并md
    final_md_path_obj = local_dir_obj / pdf_path_obj.stem / f"{pdf_path_obj.stem}.md"
    md_path_obj = step_merge_md(part_md_path_obj_list, final_md_path_obj)

    # 5.更新md_path
    state["md_path"] = str(md_path_obj)

    add_done_task(task_id, "node_pdf_to_md")

    return state


if __name__ == "__main__":
    # 单元测试：验证PDF转MD全流程
    logger.info("===== 开始node_pdf_to_md节点单元测试 =====")

    logger.info(f"测试获取根地址：{PROJECT_ROOT}")

    test_pdf_path = PROJECT_ROOT / "doc" / "hak180产品安全手册.pdf"

    # 构造测试状态
    test_state = create_default_state(
        task_id="test_pdf2md_task_001",
        pdf_path=test_pdf_path,
        local_dir=PROJECT_ROOT / "output"
    )

    node_pdf_to_md(test_state)

    logger.info("===== 结束node_pdf_to_md节点单元测试 =====")
