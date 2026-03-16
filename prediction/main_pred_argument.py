import re
import json
import time
import queue
import threading
from dataclasses import dataclass
from typing import Dict, Any, List, Optional

from tqdm.auto import tqdm
from openai import OpenAI

# ===================== 可调参数 =====================
# LLM 服务配置（按你本地部署改）
MODEL_NAME = "Qwen2.5-32B-Instruct-Arguments"
BASE_URL = "http://localhost:8008/v1"
API_KEY = "EMPTY"

SEED_PATH = "./pred_triggers_final.json"  # 输入：含 event_type + trigger_offset (+ 可选 time_offset)
TEXT_PATH = "../raw_data/test_2.json"  # 输入：id -> news_content
OUT_PATH = "result.json"  # 输出：与原 pred.json 兼容

# 并发与鲁棒性
WORKERS = 24  # 消费者线程数
MAX_RETRIES = 3  # LLM 请求最大重试
RETRY_BASE_SLEEP = 1.0  # 重试指数回退起始秒
REQ_TIMEOUT = 60  # 单次请求超时
QPS_LIMIT = None  # 每秒请求上限，如需要节流设为正数（例如 5）

# ===================== 你的原有配置（原样沿用） =====================
event_arguments_dict = {
    "攻击": ["地点", "攻击方", "攻击方武器", "被攻击方", "死伤情况", "损失情况", "攻击影响", "攻击目的"],
    "抵达": ["主体", "目的地", "出发地"],
    "出发": ["主体", "目的地", "出发地"],
    "演习": ["地点", "演习方", "演习类型", "演习持续时间", "演习内容", "演习目的"],
    "训练": ["地点", "训练方", "训练内容", "持续时间", "训练目的"],
    "测试": ["地点", "测试方", "测试装备型号", "测试内容", "测试装备功能特点"],
    "访问": ["地点", "访问方", "被访问方", "访问目的", "访问持续时间"],
    "活动": ["地点", "活动举办方", "活动参与者", "活动内容", "活动目的"],
    "巡航": ["地点", "任务执行方", "巡航装备", "巡航类型", "巡航持续时间"],
    "坠机": ["地点", "坠机方", "坠机装备型号", "死伤情况", "坠机原因"],
    "协议": ["地点", "协议参与方", "协议内容", "协议目的"],
    "部署": ["地点", "部署方", "部署装备型号", "部署目的"],
    "购买": ["购买方", "销售方", "购买装备型号", "购买规模", "购买金额", "购买目的"],
    "故障": ["地点", "故障装备名称", "故障原因", "死伤情况"]
}

input_template = '''
提取与输出规则:
1. 严格按[{class_names}]顺序输出每个类别对应的论元。
2. 提取每个类别对应的论元，若同一类别在文中存在多个不同指代的论元，需用 “@” 分隔各个论元并分别提取
3. 对于不同类别之间的论元用 “;” 分隔
4. 文中未提及的类别，其对应的论元分类统一填写 “无”。
5. 所有值必须直接使用文本原文，不得修改或添加内容。并且仅输出文本内容，不包含 “地点：” 等分类标签，结尾以 “;” 结束。

请仔细阅读以下新闻内容，识别文本中⸢{trigger_word}⸥触发词所指代的{event_type}类型事件，并从文本中提取以下{num_class}类论元信息：{class_info}。
新闻内容:
'''.strip()

argument_system_instruction = '你是专注于特定事件论元提取的工具，需围绕文本中“⸢”与“⸥”符号界定的触发词所指代的事件，完成信息提取任务。'

# ===================== LLM 客户端与节流 =====================
_client_local = threading.local()
_last_req_ts = 0.0
_last_req_lock = threading.Lock()


def _get_client() -> OpenAI:
    if not hasattr(_client_local, "client"):
        _client_local.client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=REQ_TIMEOUT)
    return _client_local.client


def _qps_gate():
    global _last_req_ts
    if not QPS_LIMIT or QPS_LIMIT <= 0:
        return
    with _last_req_lock:
        now = time.time()
        min_interval = 1.0 / QPS_LIMIT
        wait = _last_req_ts + min_interval - now
        if wait > 0:
            time.sleep(wait)
            now = time.time()
        _last_req_ts = now


# ===================== 核心函数（与你原脚本一致） =====================
PADDING = 1024


def build_processed_content(text: str, trig_s: int, trig_e: int, padding: int = PADDING) -> str:
    left = max(trig_s - padding, 0)
    right = min(trig_e + padding, len(text))
    return f"{text[left:trig_s]}⸢{text[trig_s:trig_e]}⸥{text[trig_e:right]}"


def call_llm(system: str, user: str, max_tokens: int = 512, temperature: float = 0.0) -> str:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            _qps_gate()
            client = _get_client()
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                max_tokens=max_tokens,
                temperature=temperature
            )
            content = resp.choices[0].message.content or ""
            return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        except Exception:
            if attempt == MAX_RETRIES:
                return ""
            time.sleep(RETRY_BASE_SLEEP * (2 ** (attempt - 1)))
    return ""


def normalize_parts(resp: str, k: int) -> List[str]:
    if not resp:
        return ["无"] * k
    if not resp.endswith(";"):
        resp += ";"
    parts = [p.strip() for p in resp.split(";") if p.strip() != ""]
    if len(parts) < k:
        parts += ["无"] * (k - len(parts))
    if len(parts) > k:
        parts = parts[:k]
    return parts


def closest_offset(full_text: str, span: str, anchor: int) -> Optional[Dict[str, Any]]:
    if not span or span == "无":
        return None
    hits = []
    i = 0
    while True:
        i = full_text.find(span, i)
        if i == -1:
            break
        hits.append(i)
        i += 1
    if not hits:
        return None
    s = min(hits, key=lambda x: abs(x - anchor))
    return {"text": span, "offset": [s, s + len(span)]}


def extract_one_event(full_text: str,
                      event_type: str,
                      trig_offset: List[int],
                      time_offset: Optional[List[int]] = None) -> Optional[Dict[str, Any]]:
    if event_type not in event_arguments_dict:
        return None

    trig_s, trig_e = trig_offset
    args_keys = event_arguments_dict[event_type]
    processed = build_processed_content(full_text, trig_s, trig_e, PADDING)

    instruction = input_template.format(
        trigger_word=full_text[trig_s:trig_e],
        event_type=event_type,
        num_class=len(args_keys),
        class_info="、".join(args_keys),
        class_names=";".join(args_keys + [""])
    )

    user = instruction + "\n" + processed
    resp = call_llm(argument_system_instruction, user)

    parts = normalize_parts(resp, k=len(args_keys))
    anchor = trig_s

    arguments = []
    for key, seg in zip(args_keys, parts):
        if seg == "无":
            arguments.append({"argument_key": key, "argument_value": []})
        else:
            vals = []
            for v in [x for x in seg.split("@") if x.strip()]:
                hit = closest_offset(full_text, v.strip(), anchor)
                if hit:
                    vals.append(hit)
            arguments.append({"argument_key": key, "argument_value": vals})

    event_obj = {
        "event_type": event_type,
        "event_trigger_word": {
            "text": full_text[trig_s:trig_e],
            "offset": [trig_s, trig_e]
        },
        "event_time": None if not time_offset else {
            "text": full_text[time_offset[0]:time_offset[1]],
            "offset": [time_offset[0], time_offset[1]]
        },
        "arguments": arguments
    }
    return event_obj


# ===================== 读入数据 =====================
def load_seed_items(path: str) -> List[Dict[str, Any]]:
    return json.load(open(path, "r", encoding="utf-8"))


def load_text_map(text_path: str) -> Dict[Any, str]:
    obj = json.load(open(text_path, "r", encoding="utf-8"))
    if isinstance(obj, list):
        return {it["id"]: it["news_content"] for it in obj if "id" in it and "news_content" in it}
    if isinstance(obj, dict):
        m = {}
        for k, v in obj.items():
            try:
                kk = int(k)
            except Exception:
                kk = k
            m[kk] = v
        return m
    return {}


# ===================== 任务与并发 =====================
@dataclass(frozen=True)
class EventTask:
    doc_id: Any
    seed_index: int
    full_text: str
    event_type: str
    trig_offset: List[int]
    time_offset: Optional[List[int]]


task_queue: "queue.Queue[Optional[EventTask]]" = queue.Queue(maxsize=WORKERS * 2)
results_map: Dict[Any, Dict[int, Dict[str, Any]]] = {}
results_lock = threading.Lock()


def producer(seed_items: List[Dict[str, Any]], id2text: Dict[Any, str]):
    total_events = 0
    for item in seed_items:
        doc_id = item["id"]
        full_text = id2text.get(doc_id)
        seeds = []
        if isinstance(full_text, str) and full_text:
            seeds = item.get("events_seed", [])
            if not seeds and "events" in item and isinstance(item["events"], list):
                seeds = item["events"]

        for si, sd in enumerate(seeds):
            trig = sd.get("trigger_offset") or (sd.get("event_trigger_word") or {}).get("offset")
            if not trig or not isinstance(trig, list) or len(trig) != 2:
                continue
            tim = sd.get("time_offset") or (sd.get("event_time") or {}).get("offset")
            task_queue.put(EventTask(
                doc_id=doc_id,
                seed_index=si,
                full_text=full_text,
                event_type=sd["event_type"],
                trig_offset=trig,
                time_offset=tim
            ))
            total_events += 1

    # 投递哨兵
    for _ in range(WORKERS):
        task_queue.put(None)
    return total_events


def consumer(progress: tqdm):
    while True:
        task = task_queue.get()
        if task is None:
            task_queue.task_done()
            break

        try:
            ev = extract_one_event(
                full_text=task.full_text,
                event_type=task.event_type,
                trig_offset=task.trig_offset,
                time_offset=task.time_offset
            )
            if ev is not None:
                with results_lock:
                    bucket = results_map.setdefault(task.doc_id, {})
                    bucket[task.seed_index] = ev
        finally:
            progress.update(1)
            task_queue.task_done()


# ===================== 主流程 =====================
def main():
    seed_items = load_seed_items(SEED_PATH)
    id2text = load_text_map(TEXT_PATH)

    # 标记无正文的 id
    missing_ids = set()
    for it in seed_items:
        doc_id = it["id"]
        if not isinstance(id2text.get(doc_id), str) or not id2text.get(doc_id):
            missing_ids.add(doc_id)

    # 先把要处理的事件数算出来（用于进度条）
    preview_tasks = 0
    for it in seed_items:
        doc_id = it["id"]
        full_text = id2text.get(doc_id)
        if not isinstance(full_text, str) or not full_text:
            continue
        seeds = it.get("events_seed", [])
        if not seeds and "events" in it and isinstance(it["events"], list):
            seeds = it["events"]
        for sd in seeds:
            trig = sd.get("trigger_offset") or (sd.get("event_trigger_word") or {}).get("offset")
            if trig and isinstance(trig, list) and len(trig) == 2:
                preview_tasks += 1

    with tqdm(total=preview_tasks, desc="事件并发处理中", unit="event") as pbar:
        # 启动消费者
        consumers = [threading.Thread(target=consumer, args=(pbar,), daemon=True) for _ in range(WORKERS)]
        for t in consumers:
            t.start()

        # 生产者投递任务
        total_events = producer(seed_items, id2text)

        # 等待队列空
        task_queue.join()
        for t in consumers:
            t.join()

    # 汇总：保持每篇文档内部事件顺序与输入一致
    out_list = []
    for item in seed_items:
        doc_id = item["id"]
        if doc_id in missing_ids:
            print(f"[WARN] id={doc_id} 在 {TEXT_PATH} 中未找到 news_content，已输出空 events。")
            out_list.append({"id": doc_id, "events": []})
            continue

        seeds = item.get("events_seed", [])
        if not seeds and "events" in item and isinstance(item["events"], list):
            seeds = item["events"]

        doc_results = results_map.get(doc_id, {})
        ordered = []
        for idx in range(len(seeds)):
            if idx in doc_results:
                ordered.append(doc_results[idx])
            else:
                # 该事件构造失败/推理失败则跳过
                pass
        out_list.append({"id": doc_id, "events": ordered})

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out_list, f, ensure_ascii=False, indent=2)

    print(f"✅ 已生成结果文件：{OUT_PATH}")


if __name__ == "__main__":
    main()
