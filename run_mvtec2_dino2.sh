#!/bin/bash

# GLASS + DiffuseMix 訓練腳本

# 【階段 1】DiffuseMix 圖像生成與篩選
#   1. 使用 Stable Diffusion 生成 DiffuseMix 增強圖像
#   2. 使用預訓練的 teacher model 評估並篩選圖像
#   3. 循環執行直到達到目標數量
#   4. 保存合格的圖像到 results/diffusemix_samples/<類別>/
#
# 【階段 2】使用預先生成的圖像進行微調訓練
#   1. 載入階段 1 生成的 DiffuseMix 圖像
#   2. 在預訓練的 GLASS 模型基礎上進行微調
#   3. 訓練過程中隨機載入預先生成的圖像

# ===== 路徑配置 =====
# MVTec AD-2 資料集路徑
datapath=./dataset/mvtec_ad_2

# DTD 紋理資料集路徑(用於 LAS 異常合成)
augpath=./dataset/dtd/images

# 預訓練模型資料夾路徑
pretrain_model_dir=./pretrain_model

# ===== 類別配置 =====
classes=(can fabric fruit_jelly rice sheet_metal vial wallplugs walnuts)

# ===== 輸出配置 =====
results_path='results'
log_project='glass_diffusemix'
log_group='diffusemix_finetune'
run_name='finetune'

# ===== DiffuseMix 生成與篩選配置（第一階段）=====
# 每個類別的目標圖片數量
target_count=300

# 預設異常分數閾值
default_threshold=0.6

# 各類別特定的異常分數閾值
# 根據實驗結果設定的各類別最佳閾值
class_thresholds="can:0.7,fabric:0.6,fruit_jelly:0.9,rice:0.95,sheet_metal:0.85,vial:0.85,wallplugs:0.7,walnuts:0.65"

# 每次生成的圖片批次大小
gen_batch_size=30
# Stable Diffusion InstructPix2Pix 模型 ID
model_id='timbrooks/instruct-pix2pix'
# DiffuseMix 運行設備
diffusemix_device='cuda'

# ===== DiffuseMix 圖像目錄配置（第二階段使用）=====
# 預先生成的 DiffuseMix 圖像目錄（第一階段的輸出）
diffusemix_image_dir="./results/diffusemix_samples"

# ===== 訓練參數配置 =====
gpu=0
seed=0
batch_size=8
meta_epochs=460
eval_epochs=1
lr=0.0001

# ===== 模型架構配置 =====
backbone='dinov2_vitb14'
pretrain_embed_dimension=768
target_embed_dimension=768

# ===== 執行選項 =====
# 設定為 true 時執行階段 1（圖像生成），false 時跳過階段 1
RUN_STAGE1=true

# ===== Checkpoint 恢復選項 =====
# 設定為 true 時從 checkpoint 恢復訓練
RESUME_TRAINING=true
# 指定要恢復的 epoch（若不指定則使用最佳 checkpoint）
# 留空則自動使用最佳 checkpoint
RESUME_EPOCH=""

# ===== 切換至專案根目錄 =====
cd ./GLASS_DiffuseMix

# # ===== 階段 1: DiffuseMix 圖像生成與篩選 =====
if [ "$RUN_STAGE1" = true ]; then
    echo "============================================"
    echo "階段 1: DiffuseMix 圖像生成與篩選"
    echo "============================================"
    python ./GLASS_DiffuseMix/generate_and_filter_diffusemix.py \
        --data_path $datapath \
        --pretrain_model_dir $pretrain_model_dir \
        --classes ${classes[@]} \
        --model_id $model_id \
        --diffusemix_device $diffusemix_device \
        --target_count $target_count \
        --threshold $default_threshold \
        --class_thresholds "$class_thresholds" \
        --batch_size $gen_batch_size \
        --guidance_scale 7.5 \
        --backbone $backbone \
        --layers_to_extract_from blocks.3 blocks.7 blocks.11 \
        --pretrain_embed_dimension $pretrain_embed_dimension \
        --target_embed_dimension $target_embed_dimension \
        --img_size 224 \
        --output_dir $results_path/diffusemix_samples \
        --gpu $gpu

    if [ $? -ne 0 ]; then
        echo "✗ DiffuseMix 圖像生成與篩選失敗！"
        exit 1
    fi

    echo "✓ DiffuseMix 圖像生成與篩選完成！"
    echo ""
else
    echo "============================================"
    echo "跳過階段 1（使用已存在的 DiffuseMix 圖像）"
    echo "============================================"
    # 檢查 DiffuseMix 圖像目錄是否存在
    if [ ! -d "$diffusemix_image_dir" ]; then
        echo "✗ 錯誤：DiffuseMix 圖像目錄不存在: $diffusemix_image_dir"
        echo "  請設定 RUN_STAGE1=true 以生成 DiffuseMix 圖像"
        exit 1
    fi
    echo "✓ 找到 DiffuseMix 圖像目錄: $diffusemix_image_dir"
    echo ""
fi

# ===== 階段 2: 執行微調訓練（使用預先生成的 DiffuseMix 圖像）=====
echo "============================================"
echo "階段 2: 微調訓練"
echo "============================================"
echo "📌 使用參數："
echo "  - Backbone: $backbone"
echo "  - Batch Size: $batch_size"
echo "  - Epochs: $meta_epochs"
echo "  - Learning Rate: $lr"
echo "  - DiffuseMix 圖像目錄: $diffusemix_image_dir"
if [ "$RESUME_TRAINING" = true ]; then
    echo "  - 恢復訓練: 是"
    if [ -n "$RESUME_EPOCH" ]; then
        echo "  - 恢復 Epoch: $RESUME_EPOCH"
    else
        echo "  - 恢復 Epoch: 最佳 checkpoint"
    fi
fi
echo "============================================"

RESUME_ARGS=""
if [ "$RESUME_TRAINING" = true ]; then
    RESUME_ARGS="--resume"
    if [ -n "$RESUME_EPOCH" ]; then
        RESUME_ARGS="$RESUME_ARGS --resume_epoch $RESUME_EPOCH"
    fi
fi

python ./GLASS_DiffuseMix/finetune_diffusemix.py \
    --pretrain_model_dir $pretrain_model_dir \
    --data_path $datapath \
    --aug_path $augpath \
    --classes ${classes[@]} \
    --diffusemix_image_dir $diffusemix_image_dir \
    --dataset_name mvtec_2 \
    --gpu $gpu \
    --seed $seed \
    --batch_size $batch_size \
    --num_workers 16 \
    --resize 224 \
    --imagesize 224 \
    --backbone $backbone \
    --layers_to_extract_from blocks.3 blocks.7 blocks.11 \
    --pretrain_embed_dimension $pretrain_embed_dimension \
    --target_embed_dimension $target_embed_dimension \
    --patchsize 3 \
    --meta_epochs $meta_epochs \
    --eval_epochs $eval_epochs \
    --dsc_layers 2 \
    --dsc_hidden 1024 \
    --dsc_margin 0.5 \
    --pre_proj 1 \
    --mining 1 \
    --noise 0.015 \
    --radius 0.75 \
    --p 0.5 \
    --lr $lr \
    --svd 0 \
    --step 20 \
    --limit 392 \
    --rotate_degrees 0 \
    --translate 0 \
    --scale 0.0 \
    --brightness 0.0 \
    --contrast 0.0 \
    --saturation 0.0 \
    --gray 0.0 \
    --hflip 0.0 \
    --vflip 0.0 \
    --distribution 0 \
    --mean 0.5 \
    --std 0.1 \
    --fg 1 \
    --rand_aug 1 \
    --downsampling 8 \
    --results_path $results_path \
    --log_group $log_group \
    --log_project $log_project \
    --run_name $run_name \
    $RESUME_ARGS

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ 錯誤：階段 2 微調訓練失敗！"
    echo "============================================"
    exit 1
fi

echo "============================================"
echo "所有階段完成！"
echo "============================================"