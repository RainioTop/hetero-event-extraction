# 数据增强

## 一、triggers目录: 触发词训练数据生成

### 1. data_processor_step1 (步骤1: 长文本分片)

目的: 对文本数据集进行片段分割，将长文本切分成符合指定长度限制的短片段（避免单文本过长）。

运行方式:

```shell
python data_processor_step1.py
```

执行后会在 precessed_s1 文件夹下生成 `{dataset_name}_precessed_s1.json` 格式的分片后的数据集。

### 2. data_processor_step1 (步骤2: 训练数据生成)

目的: 标记所有可能的触发词，并根据标记和赛方提供的数据给出正确结果，用于训练的数据。

运行方式:

```shell
python data_processor_step2.py
```

执行后会在当前 `final_trigger_sft` 文件夹下下生成 `{dataset_name}_trigger.jsonl` 格式的数据集。

## 二、triggers目录: 触发词训练数据生成

### data_processor_arg

目的: 生成用于论元提取微调的数据。

运行方式:

```shell
python data_processor_arg.py
```

执行后会在当前 `final_argument_sft` 目录下生成 `{dataset_name}_argument.jsonl` 格式的数据集。
