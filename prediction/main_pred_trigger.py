import re
import json

from tqdm.auto import tqdm
from openai import OpenAI, BadRequestError

LLM_MODEL = "Qwen2.5-32B-Instruct-Triggers"
# 配置客户端，指向 LMDeploy 部署的服务地址
client = OpenAI(base_url="http://localhost:8901/v1", api_key="not_needed")

trigger_system_instruction = '''
你是一个事件触发词提取模型。你的任务是分析输入文本，提取最具代表性的事件触发词及其时间表述。请严格遵循以下规则：
【任务目标】
- 从文本中选取每个事件的唯一代表性触发词。
- 输出统一格式，保证可解析性和鲁棒性。
【规则说明】
1. 输入文本中包含多个被标注的触发词，格式为：
   [id.{触发词类型}:触发词文本]
2. 忽略以下情况：
   - 触发词在上下文中不完整（如片段、缺词）。
   - 标注错误或语境不支持该触发词。
   - 泛指或非独立事件，例如，事件为其他事件的补充描述。
3. 选择标准：
   - 严格筛选：逐一检查触发词，忽略不完整、类型不符、语境不支持或仅为背景描述的触发词；同一事件只保留一个最具代表性的触发词，避免重复。
   - 每个事件只选取一个最具代表性的触发词。
   - 代表性依据：该触发词是否能概括事件的核心含义。
   - 确保每个事件是独立的，不是其他事件的附属或补充。
4. 时间提取：
   - 提取原文中出现的对事件发生时间表述（如“当地时间11月20日”、“2023年10月”、“上月”、“日前”）。
   - 保留原文表述，不需推算具体日期。
5. 输出格式：
   - 每个事件输出一条：触发词类型@id@触发事件时间;
   - 如果一个触发词有多个类型，只选最符合语境的一个。
   - 按照事件在文本中出现的先后顺序输出。
6. 特殊情况：
   - 如果整篇文本没有符合规则的触发词，固定输出：@@;
'''.strip()


def infer(system_prompt: str, question: str, model: str = "Qwen2.5-0.5B-Instruct", **kwargs) -> str:
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    messages.append({"role": "user", "content": question + ' /no_think'})
    params = {
        "model": model,
        "messages": messages,
        "max_tokens": kwargs.pop('max_tokens', 512),
        "temperature": kwargs.pop('temperature', 0.0),
        # "top_k": kwargs.pop('top_k', 1.0),
        # "do_sample": kwargs.pop('do_sample', False),
        "stream": kwargs.pop('stream', False),
        **kwargs
    }
    try:
        response = client.chat.completions.create(**params)
        response_content = response.choices[0].message.content
        response_content = re.sub(r'<think>.*?</think>', '', response_content, flags=re.DOTALL).strip('\n\r')
    except BadRequestError as e:
        return "@@;"
    return response_content


def get_closest_word_offset(news_content, argument_text, trigger_offset):
    # 收集所有搜索字符串位置
    s_positions = [i for i in range(len(news_content) - 1) if news_content.startswith(argument_text, i)]
    if not s_positions:
        return {
            "text": argument_text,
            "offset": [0, 0]
        }  # 无搜索字符串
    else:
        # 找最小距离的位置
        closest = min(s_positions, key=lambda x: abs(x - trigger_offset))
        # print(f"最近的'{argument_text}'在位置：{closest}")
        return {
            "text": argument_text,
            "offset": [closest, closest + len(argument_text)]
        }


def get_events(raw_content, input, triggers_pos, offset):
    # 事件触发词提取, 每轮都是全新对话，仅包含系统提示和当前输入
    # print(trigger_system_instruction, '\n', news_content)
    trigger_response = infer(trigger_system_instruction, input, LLM_MODEL)
    if trigger_response == "@@;":
        return []

    events = []
    for ev_str in trigger_response.split(';')[:-1]:
        event_trigger_word = {}
        trigger_info = ev_str.split('@')
        if len(trigger_info) <= 2:
            # print(trigger_response)
            continue
        if int(trigger_info[1]) > len(triggers_pos):
            continue
        event_trigger_word_offset = triggers_pos[int(trigger_info[1]) - 1]
        event_time = trigger_info[2]
        event_trigger_word['text'] = raw_content[event_trigger_word_offset[0]:event_trigger_word_offset[1]]
        event_trigger_word['offset'] = event_trigger_word_offset

        # 处理offset
        event = {
            "event_type": trigger_info[0],
            "event_trigger_word": event_trigger_word,
            "event_time": get_closest_word_offset(raw_content, event_time, event_trigger_word_offset[0])
        }
        # print(offset)
        for key in ['event_trigger_word', 'event_time']:
            event[key]['offset'][0] += offset
            event[key]['offset'][1] += offset
        events.append(event)
    return events


import queue
import threading

work = 24
news_dict = dict()
lock = threading.Lock()
ev_queue = queue.Queue(maxsize=work)

with open('../raw_data/test_2.json', 'r', encoding='utf-8') as rtf:
    raw_datas = json.load(rtf)

with open('../data_augmentation/triggers/final_trigger_sft/test_2_trigger.jsonl', 'r', encoding='utf-8') as ptf:
    news_data_dict = {}  # [id->新闻文本]的字典
    for item in ptf:
        data = json.loads(item.strip())
        data_id = data["id"]
        if data_id in news_data_dict:
            news_data_dict[data_id].append(data)
        else:
            news_data_dict[data_id] = [data]


# 生产者进程：向队列中放入数据
def producer():
    for raw_data in tqdm(raw_datas, desc="新闻解析进度", total=len(raw_datas), unit="条", leave=False):
        ev_queue.put(raw_data, timeout=200)  # 放入队列
    # 发送结束信号（每个worker一个哨兵值）
    for _ in range(work):
        ev_queue.put(None)  # 哨兵值


# 消费者进程：从队列中取数据处理
def consumer():
    while True:
        raw_data = ev_queue.get()  # 取出数据（阻塞等待）
        if raw_data is None:
            ev_queue.task_done()
            break
        events = []
        events_set = set()
        id = raw_data['id']
        news_data_list = news_data_dict[id]
        for news_data in news_data_list:
            input = news_data['input']
            raw_content = news_data['raw_content']
            triggers_pos = news_data['triggers_pos']
            offset = news_data['offset'][0] if 'offset' in news_data else 0
            current_events = get_events(raw_content, input, triggers_pos, offset)
            for ev in current_events:
                event_trigger_word_offset = (ev['event_trigger_word']['offset'][0],
                                             ev['event_trigger_word']['offset'][1])
                if event_trigger_word_offset not in events_set:
                    events.append(ev)
                    events_set.add(event_trigger_word_offset)
        raw_data['events'] = events
        ev_queue.task_done()

        lock.acquire()
        try:
            news_dict[id] = raw_data
        finally:
            lock.release()


if __name__ == '__main__':
    # 创建1个生产者，3个消费者
    producer_thread = threading.Thread(target=producer)

    consumer_threads = []
    for i in range(work):
        consumer_thread = threading.Thread(target=consumer)
        consumer_threads.append(consumer_thread)
    # 启动所有线程
    producer_thread.start()
    for thread in consumer_threads:
        thread.start()
    # 等待生产者完成
    producer_thread.join()
    print("生产者已完成，等待队列清空...")
    # 等待所有任务完成
    ev_queue.join()
    print("所有任务处理完成")
    # 等待消费者线程退出
    for thread in consumer_threads:
        thread.join()
    print("所有线程完成，程序结束")

    pred_datas = []
    for raw_data in tqdm(raw_datas, desc="数据结果生成进度", total=len(raw_datas), unit="条", leave=False):
        if raw_data['id'] in news_dict:
            pred_datas.append(news_dict[raw_data['id']])

    print(len(pred_datas))
    with open("pred_triggers_final.json", "w", encoding="utf-8") as f:
        json.dump(pred_datas, f, ensure_ascii=False, indent=2)
