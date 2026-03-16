# 模型训练

## 一、环境准备

我们的模型需要训练`触发词判断`模型和`论元提取`模型, 每个模型训练均需要大约80G的显存来训练, 可以使用 `2 * A100 40G`
来分别训练两个模型。或者使用 `4 * A100 40G` 同时训练两个模型。

运行环境需要准备 docker 环境并安装 NVIDIA Container Toolkit 保证容器中能够GPU。在宿主机中提前创建
`/mnt/work/ms-swift/models`, `/mnt/work/ms-swift/triggers`, `/mnt/work/ms-swift/arguments` 文件夹用于目录挂载。

然后将 `data_augmentation` 中 `triggers/final_trigger_sft` 和 `arguments/final_argument_sft` 中的训练集内容分别放到
`/mnt/work/ms-swift/triggers`, `/mnt/work/ms-swift/arguments` 目录下。
同时，将当前目录的 `main_trigger_train_final.sh` 和 `main_argument_train_final.sh` 分别放到
`/mnt/work/ms-swift/triggers`, `/mnt/work/ms-swift/arguments` 目录下。

### 训练环境搭建([ms-swift](https://github.com/modelscope/ms-swift))

```shell
# 使用docker搭建ms-swift，并挂载本地目录
docker run --gpus all -it -d \
  --shm-size=8g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --network=host \
  --ipc=host \
  -v /etc/passwd:/etc/passwd:ro \
  -v /etc/group:/etc/group:ro \
  -u $(id -u):$(id -g) \
  -v $HOME/.cache:/cache \
  -v $HOME/.config:/config \
  -v /mnt/work/ms-swift:/ms-swift \
  --name ms-swift-container \
  modelscope-registry.cn-hangzhou.cr.aliyuncs.com/modelscope-repo/modelscope:ubuntu22.04-cuda12.8.1-py311-torch2.8.0-vllm0.11.0-modelscope1.31.0-swift3.9.1

# 进入容器终端: 需要操作时, 通过命名进入, 训练和权重合并需要在容器中进行
docker exec -it ms-swift-container /bin/bash
```

## 二、训练流程

首先使用 huggingface-cli / modelscope 将 Qwen2.5-32B-Instruct 模型下载到宿主机的 `/mnt/work/ms-swift/models` 目录下

```shell
pip install modelscope
modelscope download --model Qwen/Qwen2.5-32B-Instruct --local_dir /mnt/work/ms-swift/models/Qwen2.5-32B-Instruct
```

### 1. 触发词训练

```shell
docker exec -it ms-swift-container /bin/bash
cd /ms-swift/triggers
nohup sh main_trigger_train_final.sh > train.log 2>&1 &
tail -f train.log
```

### 2.论元训练

```shell
docker exec -it ms-swift-container /bin/bash
cd /ms-swift/arguments
nohup sh main_argument_train_final.sh > train.log 2>&1 &
tail -f train.log
```

### 3. 权重合并

在 docker 容器中的 `/ms-swift/triggers`, `/ms-swift/arguments` 目录下分别合并各自模型的权重。

**<span style="font-size: 20px;">注意: </span>**
最终的权重选择时, trigger模型使用 `eval_bleu-4` 指标最高的 checkpoint。
argument模型使用 `eval_token_acc` 指标最高的 checkpoint。
!!! 不要使用日志输出的 best_model_checkpoint !!!

```shell
CUDA_VISIBLE_DEVICES=0,1 swift export \
    --adapters output/vx-xxx/checkpoint-xxx \
    --merge_lora true
```

最后会生成一个 `output/vx-xxx/checkpoint-xxx-merged` 文件夹, 即为最终微调后的模型。