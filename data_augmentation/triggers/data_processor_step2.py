import re
import json
import hanlp
import random

from tqdm.auto import tqdm

random.seed(42)  # 种子设为 42
tokenizer = hanlp.load(hanlp.pretrained.tok.COARSE_ELECTRA_SMALL_ZH)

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

raw_data_path = '../../raw_data/'

def get_type_to_trigger_dict():
    train_datas = json.load(open(f"{raw_data_path}/train_1.json", "r", encoding="utf-8")) + json.load(
        open(f"{raw_data_path}/train_2.json", "r", encoding="utf-8"))
    valid_datas = json.load(open(f"{raw_data_path}/valid_1.json", "r", encoding="utf-8"))

    type_to_trigger_dict = {}
    for data in (train_datas + valid_datas):
        events = data['events']
        for ev in events:
            event_type = ev['event_type']
            event_trigger_word = ev['event_trigger_word']['text']
            if event_type in type_to_trigger_dict:
                tr_set = type_to_trigger_dict[event_type]
                tr_set.add(event_trigger_word)
            else:
                # 如果事件类型不存在，创建新的集合并添加
                tr_set = set()
                tr_set.add(event_trigger_word)
                type_to_trigger_dict[event_type] = tr_set
    return type_to_trigger_dict


def get_trigger_to_type_dict(type_to_trigger_dict):
    # 构建反向映射：触发词 → 类型列表
    trigger_to_types_dict = {}
    for trigger_type, triggers in type_to_trigger_dict.items():
        for trigger in triggers:
            # 如果触发词已在字典中，追加类型；否则新建列表
            if trigger in trigger_to_types_dict:
                trigger_to_types_dict[trigger].append(trigger_type)
            else:
                trigger_to_types_dict[trigger] = [trigger_type]
    return trigger_to_types_dict


def filter_triggers(content, triggers):
    trigger_list = []
    for trigger in triggers:
        s = content[trigger[0]:trigger[1]]
        s_start = trigger[0] - 5 if trigger[0] - 5 > 0 else 0
        s_end = len(content) if trigger[1] + 5 > len(content) else trigger[1] + 5
        s_append = content[s_start:s_end]
        tokens = tokenizer(s_append)
        if s in list(tokens) or \
                any(s in tk for tk in tokens) or \
                any(tokens[i] == s[:int(len(s) / 2)] and tokens[i + 1] == s[int(len(s) / 2):] for i in
                    range(len(tokens) - 1)):
            trigger_list.append(trigger)
        else:
            pass

    # 按第一个数分组，保留每组中长度最大的
    first_dict = {}
    for a, b in trigger_list:
        length = b - a
        # 只保留合法的区间（避免a >= b的无效数据）
        if a >= b:
            continue
        if a not in first_dict or length > first_dict[a][1]:
            first_dict[a] = ((a, b), length)

    # 按第二个数分组，保留每组中长度最大的
    second_dict = {}
    for tup, length in first_dict.values():
        b = tup[1]
        if b not in second_dict or length > second_dict[b][1]:
            second_dict[b] = (tup, length)

    # 提取中间结果并按起始位置a排序
    sorted_triggers = sorted([tup for tup, _ in second_dict.values()], key=lambda x: x[0])

    # 过滤：如果后一个的开始在前一个的[开始, 结束]范围内，则去除后一个
    filtered = []
    for tup in sorted_triggers:
        a, b = tup
        # 检查当前元组是否与已保留的最后一个元组冲突
        if filtered:
            last_a, last_b = filtered[-1]
            # 如果当前元组的开始在前一个的范围内，则跳过
            if last_a <= a < last_b:
                continue
        filtered.append(tup)

    return filtered


type_to_trigger_dict = get_type_to_trigger_dict()
trigger_to_types_dict = get_trigger_to_type_dict(type_to_trigger_dict)
trigger_list = trigger_to_types_dict.keys()


def process_data(data_mode):
    with open(f'./precessed_s1/{data_mode}_precessed_s1.json', "r", encoding="utf-8") as f:
        # 读取文件全部内容，解析为 Python 列表（对应 JSON 数组）
        news_datas = json.load(f)

    i = 0
    j = 0

    out_data = []
    for news_data in tqdm(news_datas):
        # if news_data['id'] != 17017 and '罗斯福号返回纳土纳群岛附近——C-2A“灰狗”舰载运输机的飞行' not in news_data[
        #     'news_content']:
        #     continue

        events = news_data['events']
        news_content = news_data['news_content']
        output = ""
        filtered_possible_triggers_pos = []
        if len(events) == 0 and 'test' not in data_mode:
            # if random.random() < 0.5:  # 空数据仅保存20%
            #     continue
            i += 1
            output += "@@;"
        else:
            j += 1
            # 标记所有可能的触发词, 使用[1.{类型1,类型2}:触发词]的形式
            all_possible_triggers = []
            for tr in trigger_list:
                if tr in news_content:
                    matches = re.finditer(re.escape(tr), news_content)
                    positions = [(match.start(), match.end()) for match in matches]
                    all_possible_triggers += positions
            all_possible_triggers = sorted(all_possible_triggers, key=lambda x: x[0])
            all_possible_triggers = filter_triggers(news_content, all_possible_triggers)
            all_possible_triggers_pos = [news_content[pos[0]:pos[1]] for pos in all_possible_triggers]

            start_pos = 0
            word_idx = 1
            for pos, p_tr in zip(all_possible_triggers, all_possible_triggers_pos):
                replace_word = f"[{word_idx}.{{{','.join(trigger_to_types_dict[p_tr])}}}:{p_tr}]"
                p_tr_idx = news_content.find(p_tr, start_pos)
                # print(word_idx, news_content)
                if p_tr_idx == -1:
                    continue
                news_content = news_content[:p_tr_idx] + replace_word + news_content[p_tr_idx + len(p_tr):]
                start_pos = p_tr_idx + len(replace_word)
                filtered_possible_triggers_pos.append(pos)
                word_idx += 1

            events.sort(key=lambda e: e['event_trigger_word']['offset'][0])
            for event in events:
                ev_trigger_offset = (event['event_trigger_word']['offset'][0],
                                     event['event_trigger_word']['offset'][1])
                if ev_trigger_offset in filtered_possible_triggers_pos:
                    output += (f"{event['event_type']}"
                               f"@{filtered_possible_triggers_pos.index(ev_trigger_offset) + 1}"
                               f"@{event['event_time']['text']};")
                else:
                    print(news_data['news_content'][ev_trigger_offset[0]:ev_trigger_offset[1]])
        data = {
            "system": trigger_system_instruction,
            "instruction": "",
            "input": news_content,
            "output": output,
        }
        if 'test' in data_mode:
            data['id'] = news_data['id']
            data['raw_content'] = news_data['news_content']
            data['offset'] = news_data['offset'] if 'offset' in news_data else [0, 0]
            data['triggers_pos'] = filtered_possible_triggers_pos
            data = {k: v for k, v in data.items() if k not in ['system', 'output', 'instruction']}
        out_data.append(data)

    print(i, j)
    # 输出为JSONL格式（每行一个样本）
    with open(f"{data_mode}_trigger.jsonl", "w", encoding="utf-8") as f:
        for sample in out_data:  # 遍历每个样本
            json.dump(sample, f, ensure_ascii=False)  # 每个样本dump为一行JSON
            f.write("\n")  # 关键：每个样本后换行，确保JSONL格式
    return f"{data_mode}_trigger.jsonl"


if __name__ == '__main__':
    train1_data_path = process_data('train_1')
    train2_data_path = process_data('train_2')
    valid_data_path = process_data('valid_1')
    test2_data_path = process_data('test_2')
