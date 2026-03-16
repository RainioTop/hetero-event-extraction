# nohup sh main_argument_train_final.sh > train_$(date +%Y%m%d_%H%M%S).log 2>&1 &
CUDA_VISIBLE_DEVICES=0,1 PYTHONUNBUFFERED=1 \
swift sft \
    --model '../models/Qwen2.5-32B-Instruct' \
    --train_type lora \
    --attn_impl flash_attention_2 \
    --dataset  '/ms-swift/arguments/train_1_argument.jsonl'\
               '/ms-swift/arguments/train_2_argument.jsonl'\
               '/ms-swift/arguments/valid_1_argument.jsonl' \
    --split_dataset_ratio 0.05 \
    --dataset_shuffle true \
    --torch_dtype bfloat16 \
    --num_train_epochs 6 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-4 \
    --weight_decay 0.001 \
    --lora_rank 32 \
    --lora_alpha 64 \
    --lora_dropout 0.05 \
    --gradient_checkpointing true \
    --gradient_accumulation_steps 8 \
    --target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --eval_steps 200 \
    --save_steps 200 \
    --logging_steps 100 \
    --max_length 2048 \
    --output_dir output \
    --warmup_ratio 0.1 \
    --dataloader_num_workers 8 \
    --dataloader_pin_memory true \
    --model_author zyq \
    --model_name hea-extracction
