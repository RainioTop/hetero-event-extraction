import json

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
3. 所有值必须直接使用文本原文，不得修改或添加内容。并且仅输出文本内容，不包含 “地点：” 等分类标签，结尾以 “;” 结束。

请仔细阅读以下新闻内容，识别文本中⸢{trigger_word}⸥触发词所指代的{event_type}类型事件，并从文本中提取以下{num_class}类论元信息：{class_info}。
新闻内容:
'''.strip()

argument_system_instruction = '你是专注于特定事件论元提取的工具，需围绕文本中“⸢”与“⸥”符号界定的触发词所指代的事件，完成信息提取任务。'

# @@;

padding = 768


def process_data(data_mode):
    with open(f'../../raw_data/{data_mode}.json', "r", encoding="utf-8") as f:
        # 读取文件全部内容，解析为 Python 列表（对应 JSON 数组）
        news_datas = json.load(f)

    out_data = []
    for news in news_datas:
        id = news['id']
        events = news['events']
        news_content = news['news_content']

        for event in events:
            event_type = event['event_type']
            event_time = event['event_time']['text']
            event_time_offset_start = event['event_time']['offset'][0]
            event_time_offset_end = event['event_time']['offset'][1]
            trigger_word = event['event_trigger_word']['text']
            trigger_word_offset_start = event['event_trigger_word']['offset'][0]
            trigger_word_offset_end = event['event_trigger_word']['offset'][1]

            output = ""
            arg_dict = {item['argument_key']: item['argument_value'] for item in event['arguments']}
            arguments_value_list = []
            arguments_key_list = event_arguments_dict[event_type]
            for arg_key in arguments_key_list:
                args = arg_dict.get(arg_key, [])
                arg_text_arr = []
                for arg in args:
                    if (max(trigger_word_offset_start - padding, 0) <= arg['offset'][0] and
                            arg['offset'][1] <= min(trigger_word_offset_end + padding, len(news_content))):
                        arg_text_arr.append(arg['text'])
                arguments_value_list.append(arg_text_arr)
                output += f'{"无" if len(arg_text_arr) == 0 else "@".join(arg_text_arr)};'

            processed_news_content = (
                f"{news_content[max(trigger_word_offset_start - padding, 0):trigger_word_offset_start]}"
                f"⸢{news_content[trigger_word_offset_start:trigger_word_offset_end]}"
                f"⸥{news_content[trigger_word_offset_end:min(trigger_word_offset_end + padding, len(news_content))]}"
            )
            instruction = input_template.format(
                trigger_word=news_content[trigger_word_offset_start:trigger_word_offset_end],
                event_time=news_content[event_time_offset_start:event_time_offset_end],
                num_class=len(arguments_key_list),
                event_type=event_type,
                class_info="、".join(arguments_key_list),
                class_names=';'.join(arguments_key_list + ['']))
            # data = {
            #     "type": 'argument',
            #     "instruction": instruction,
            #     "input": processed_news_content,
            #     "output": output.strip('\n')
            # }
            data = {
                "system": argument_system_instruction,
                "instruction": instruction,
                "input": processed_news_content,
                "output": output.strip('\n'),
            }
            out_data.append(data)

    # 保存为JSONL文件（每行一个样本）
    with open(f"./final_argument_sft/{data_mode}_argument.jsonl", "w", encoding="utf-8") as f:
        for sample in out_data:  # 遍历每个样本
            # 每个样本单独序列化为JSON字符串，不添加缩进（避免换行符破坏格式）
            json.dump(sample, f, ensure_ascii=False)
            f.write("\n")  # 关键：每个样本后换行，确保每行一个独立JSON对象


process_data('train_1')
process_data('train_2')
process_data('valid_1')
