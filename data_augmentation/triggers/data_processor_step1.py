import json

from tqdm.auto import tqdm
from copy import deepcopy


def sentence_segmentation(dataset, max_len, overlap):
    with open(f"../../raw_data/{dataset}.json", 'r', encoding='utf-8') as f:
        news_datas = json.load(f)

    processed_data = []
    for news_data in tqdm(news_datas):
        if 'events' not in news_data:
            news_data['events'] = []

        news_id = news_data['id']
        news_content = news_data['news_content']
        events = news_data['events']
        if len(news_content) < max_len:
            for event in events:
                if 'arguments' in event:
                    del event['arguments']
            processed_data.append(news_data)
            continue

        start_idx = 0  # 滑动窗口的起始位置
        len_news_content = len(news_content)
        while start_idx < len_news_content:
            end_idx = start_idx + max_len
            for i in range(min(end_idx, len_news_content) - 1, start_idx + overlap, -1):
                if news_content[i] == '。' or news_content[i] == '！':
                    end_idx = i
                    break

            # 截取当前片段（处理最后一段可能不足 max_len 的情况）
            end_idx += 1
            chunk = news_content[start_idx:end_idx]
            current_events = []
            for event in events:
                if (
                        event['event_trigger_word']['offset'][0] > start_idx and
                        event['event_trigger_word']['offset'][1] < end_idx and
                        event['event_time']['offset'][0] > start_idx and
                        event['event_time']['offset'][1] < end_idx
                ):
                    event['event_trigger_word']['offset'][0] -= start_idx
                    event['event_trigger_word']['offset'][1] -= start_idx
                    event['event_time']['offset'][0] -= start_idx
                    event['event_time']['offset'][1] -= start_idx
                    dp_event = deepcopy(event)
                    if 'arguments' in dp_event:
                        del dp_event['arguments']
                    current_events.append(dp_event)
            processed_data.append({
                'id': news_id,
                'news_content': chunk,
                'offset': [start_idx, end_idx],
                'events': current_events
            })

            # 计算下一个窗口的起始位置（步长 = max_len - overlap）
            next_start = end_idx - overlap
            # 边界处理：避免最后一段与前一段重复（仅保留必要重叠）
            if next_start + max_len > len_news_content:
                # 若剩余文本不足 max_len，且未添加过最后一段，则直接截取剩余部分
                if end_idx + max_len > len_news_content:
                    current_events = []
                    for event in events:
                        if (
                                event['event_trigger_word']['offset'][0] > next_start and
                                event['event_trigger_word']['offset'][1] < len(news_content) and
                                event['event_time']['offset'][0] > next_start and
                                event['event_time']['offset'][1] < len(news_content)
                        ):
                            event['event_trigger_word']['offset'][0] -= next_start
                            event['event_trigger_word']['offset'][1] -= next_start
                            event['event_time']['offset'][0] -= next_start
                            event['event_time']['offset'][1] -= next_start
                            dp_event = deepcopy(event)
                            if 'arguments' in dp_event:
                                del dp_event['arguments']
                            current_events.append(dp_event)
                    if len(current_events) > 0:
                        processed_data.append({
                            'id': news_id,
                            'news_content': news_content[next_start:],
                            'offset': [next_start, len(news_content)],
                            'events': current_events,
                        })
                    break
            start_idx = next_start

    # 写入JSON文件
    with open(f'./precessed_s1/{dataset}_precessed_s1.json', 'w', encoding='utf-8') as f:
        json.dump(processed_data, f, ensure_ascii=False, indent=4)


if __name__ == '__main__':
    # 用于长文本分片，防止文本超过训练文本长度
    sentence_segmentation('train_1', 2048, 512)
    sentence_segmentation('train_2', 2048, 512)
    sentence_segmentation('valid_1', 2048, 512)
    sentence_segmentation('test_2', 2048, 512)
