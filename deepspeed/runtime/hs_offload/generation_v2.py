import torch
from deepspeed.utils import logger

@torch.no_grad()
def hs_greedy_generate(
    engine, 
    model, 
    input_ids: torch.Tensor, 
    attention_mask=None, 
    max_new_tokens=1, 
    pad_token_id=None, 
    eos_token_id=None
):
    if input_ids.size(0) != 1:
        raise NotImplementedError("[HSOffload] Currently only batch_size=1 is supported.")
        
    runtime = engine.hs_runtime
    
    # 初始化 model_kwargs (對齊 HF 的做法)
    model_kwargs = {
        "attention_mask": attention_mask,
        "use_cache": False,  # 強制關閉底層 HF cache
    }
    
    # 這是用來驅動原廠 prepare_inputs_for_generation 切換狀態的誘餌
    dummy_past = None 

    runtime.begin_prefill()
    
    # 完美對齊 utils.py 中的 greedy_search 迴圈
    for step in range(max_new_tokens):
        
        # 1. 讓模型自己準備輸入 (自動處理 Left-Padding, Position IDs 與 Slicing)
        model_inputs = model.prepare_inputs_for_generation(
            input_ids, 
            past_key_values=dummy_past, 
            **model_kwargs
        )
        
        # 將原廠算好的 position_ids 記錄給 Adapter 中的 RoPE 使用
        current_position_ids = model_inputs.get("position_ids")
        if step == 0:
            runtime.position_ids_history = current_position_ids
        else:
            runtime.position_ids_history = torch.cat(
                [runtime.position_ids_history, current_position_ids], dim=1
            )

        # 2. Forward Pass (會觸發我們的 Adapter Hooks)
        outputs = model(**model_inputs, return_dict=True)
        
        # 狀態切換
        if step == 0:
            runtime.end_prefill()
        else:
            runtime.end_decode_step()
            
        # 3. 取 Logits (如同 utils.py，無腦取 [-1] 即可)
        next_token_logits = outputs.logits[:, -1, :]
        next_tokens = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)
        
        # 4. 檢查 EOS
        if eos_token_id is not None and next_tokens.item() == eos_token_id:
            logger.info(f"[HSOffload] Reached EOS token at step {step}.")
            break
            
        # 5. 更新輸入 (對齊 HF 的 _update_model_kwargs_for_generation)
        input_ids = torch.cat([input_ids, next_tokens], dim=-1)
        
        if model_kwargs.get("attention_mask") is not None:
            model_kwargs["attention_mask"] = torch.cat(
                [model_kwargs["attention_mask"], model_kwargs["attention_mask"].new_ones((1, 1))], dim=-1
            )
        
        # 將誘餌設為 True，讓下一步的 prepare_inputs 知道進入 Decode 階段
        dummy_past = [True] 
        
        # 準備進入下一步 Decode Hook
        if step < max_new_tokens - 1:
            runtime.begin_decode_step(step + 1)

    # 迴圈結束清理
    if runtime.is_decode():
        runtime.end_decode_step()

    return input_ids