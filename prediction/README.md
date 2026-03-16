# 数据预测

## 一、模型启动

进入容器

```shell
docker exec -it ms-swift-container /bin/bash
```

触发词模型启动，需要调整 `CUDA_VISIBLE_DEVICES=0,1` 和 `--tensor_parallel_size 2` 以适应不同数量的显卡。

```shell
CUDA_VISIBLE_DEVICES=0,1 swift deploy \
    --model /ms-swift/triggers/output/vx-xxx/checkpoint-xxx-merged \
    --infer_backend vllm \
    --served_model_name Qwen2.5-32B-Instruct-Triggers \
    --vllm_max_model_len 4096 \
    --vllm_gpu_memory_utilization 0.9 \
    --vllm_max_num_seqs 32 \
    --vllm_disable_cascade_attn true \
    --tensor_parallel_size 2
```

论元模型启动（与触发词模型启动命令相同，仅修改 `--model` 和 `--served_model_name`），触发词和论元预测当前为两个独立过程，可以不同时启动两个模型，进行分开预测。

```shell
CUDA_VISIBLE_DEVICES=0,1 swift deploy \
    --model /ms-swift/arguments/output/vx-xxx/checkpoint-xxx-merged \
    --infer_backend vllm \
    --served_model_name Qwen2.5-32B-Instruct-Arguments \
    --vllm_max_model_len 4096 \
    --vllm_gpu_memory_utilization 0.9 \
    --vllm_max_num_seqs 32 \
    --vllm_disable_cascade_attn true \
    --tensor_parallel_size 2
```

## 二、结果预测

触发词预测，需要修改 `main_pred_trigger.py` 中 `client = OpenAI(base_url="http://localhost:8901/v1", api_key="not_needed")` 中的 `base_url` 为触发词模型对应的 `ip:port`。

```shell
python main_pred_trigger.py
```

执行后会在当前目录生成 `pred_triggers_final.json`

然后执行论元预测，，需要修改 `main_pred_argument.py` 中 `BASE_URL = "http://localhost:8008/v1"` 为论元模型对应的 `ip:port`。

```shell
python main_pred_argument.py
```

生成最后的结果文件 `result.json`