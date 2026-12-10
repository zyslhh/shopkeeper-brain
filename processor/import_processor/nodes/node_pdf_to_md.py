import os
import shutil
import sys
import time
from pathlib import Path

import requests

from common.config.mineru_config import mineru_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState, create_default_state
from utils.path_util import PROJECT_ROOT
from utils.task_utils import add_running_task, add_done_task


@step_log("step_inspection_path")
def step_inspection_path(state: ImportGraphState):
    print("state------------------------------", state)
    pdf_path = state["pdf_path"]
    local_dir = state["local_dir"]

    if not pdf_path:
        logger.warning("pdf_path为空，流程退出")
        raise RuntimeError("pdf_path为空，流程退出")

    if not local_dir:
        # 输出警告日志
        logger.warning(f"没有传入local_dir地址,给与默认值!")
        local_dir = PROJECT_ROOT / "output"  # Path
        state["local_dir"] = str(local_dir)

    pdf_path_obj = Path(pdf_path)
    local_dir_obj = Path(local_dir)
    print("pdf_path_obj-------------", pdf_path_obj)

    if not pdf_path_obj.is_file():
        logger.warning("pdf_path不是一个文件，请传入正确的文件")
        raise RuntimeError("pdf_path不是一个文件，请传入正确的文件")

    if not local_dir_obj.is_dir():
        logger.warning(f"local_dir:{local_dir_obj}不存在，或者不是文件夹,我们主动创建!")
        local_dir.mkdir(parents=True, exist_ok=True)

    return pdf_path_obj, local_dir_obj


@step_log("step_minerU_parsing")
def step_minerU_parsing(pdf_path_obj):
    print("pdf_path_obj-------------22222", pdf_path_obj)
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
    response = requests.post(url=url, headers=header, json=data)
    response_status_code = response.status_code
    if response_status_code != 200:
        logger.error(f"申请上传地址失败,返回状态码为:{response_status_code},请检查minerU配置!")
        raise RuntimeError(f"申请上传地址失败,返回状态码为:{response_status_code},请检查minerU配置!")

    response_dict = response.json()
    response_dict_code = response_dict.get("code")
    response_dict_msg = response_dict.get("msg")

    if response_dict_code != 0:
        logger.error(f"申请地址网络状态成功!但是业务失败!错误码:{response_dict_code},失败信息:{response_dict_msg}")
        raise RuntimeError(
            f"申请地址网络状态成功!但是业务失败!错误码:{response_dict_code},失败信息:{response_dict_msg}")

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
    print("pdf_path_obj--------------", pdf_path_obj)
    # return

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
    timeout = 600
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



@node_log("node_pdf_to_md")
def node_pdf_to_md(state: ImportGraphState) -> ImportGraphState:
    """
    节点: PDF转Markdown (node_pdf_to_md)
    为什么叫这个名字: 核心任务是将 PDF 非结构化数据转换为 Markdown 结构化数据。
    未来要实现:
    1. 调用 MinerU (magic-pdf) 工具。
    2. 将 PDF 转换成 Markdown 格式。
    3. 将结果保存到 state["md_content"]。
    """

    task_id = state["task_id"]
    add_running_task(task_id, "node_pdf_to_md")

    # 1.校验pdf_path
    pdf_path_obj, local_dir_obj = step_inspection_path(state)

    # 2.minerU解析,拿到解析地址
    zip_url = step_minerU_parsing(pdf_path_obj)

    # 3.解压并拿到.md文件
    md_path_obj = step_download_md(zip_url, local_dir_obj, stem=pdf_path_obj.stem)

    #4.更新md_path
    state["md_path"] = str(md_path_obj)

    add_done_task(task_id, "node_pdf_to_md")

    return state


if __name__ == "__main__":
    # 单元测试：验证PDF转MD全流程
    logger.info("===== 开始node_pdf_to_md节点单元测试 =====")

    logger.info(f"测试获取根地址：{PROJECT_ROOT}")

    test_pdf_path = PROJECT_ROOT / "doc" / "hak180产品安全手册-3.pdf"

    # 构造测试状态
    test_state = create_default_state(
        task_id="test_pdf2md_task_001",
        pdf_path=test_pdf_path,
        local_dir=PROJECT_ROOT / "output"
    )

    node_pdf_to_md(test_state)

    logger.info("===== 结束node_pdf_to_md节点单元测试 =====")
