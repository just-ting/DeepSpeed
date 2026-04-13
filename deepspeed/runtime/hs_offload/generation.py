import torch
import warnings
from deepspeed.utils import logger
from transformers.generation.utils import LogitsProcessorList, StoppingCriteriaList
from transformers.generation.configuration_utils import GenerationConfig

def _update_model_kwargs_for_hs_generation(model_kwargs: dict) -> dict:
    """
    For HS Offload: update attention_mask
    """
    if "attention_mask" in model_kwargs and model_kwargs["attention_mask"] is not None:
        attention_mask = model_kwargs["attention_mask"]
        model_kwargs["attention_mask"] = torch.cat(
            [attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=-1
        )
    return model_kwargs

@torch.no_grad()
def hs_greedy_search(
    engine,
    model,
    input_ids: torch.Tensor,
    logits_processor: LogitsProcessorList,
    stopping_criteria: StoppingCriteriaList,
    pad_token_id: int,
    eos_token_id: int,
    model_kwargs: dict,
):
    """
    For HS Offload: Greedy Search Loop
    """
    runtime = engine.hs_runtime
    device = input_ids.device
    
    unfinished_sequences = input_ids.new(input_ids.shape[0]).fill_(1)

    dummy_past = None 
    step_count = 0

    runtime.begin_prefill()
    
    while True:
        model_inputs = model.prepare_inputs_for_generation(
            input_ids, past_key_values=dummy_past, **model_kwargs
        )
        
        current_position_ids = model_inputs.get("position_ids")
        if dummy_past is None:
            runtime.position_ids_history = current_position_ids
        else:
            runtime.position_ids_history = torch.cat(
                [runtime.position_ids_history, current_position_ids], dim=1
            )

        outputs = model(**model_inputs, return_dict=True)
        
        if dummy_past is None:
            runtime.end_prefill()
        else:
            runtime.end_decode_step()
            
        next_token_logits = outputs.logits[:, -1, :]

        next_tokens_scores = logits_processor(input_ids, next_token_logits)
        
        # Greedy choose token
        next_tokens = torch.argmax(next_tokens_scores, dim=-1)
        
        if eos_token_id is not None:
            if pad_token_id is None:
                raise ValueError("If `eos_token_id` is defined, make sure that `pad_token_id` is defined.")
            next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        
        model_kwargs = _update_model_kwargs_for_hs_generation(model_kwargs)
        dummy_past = [True]  # Cheat prepare_inputs_for_generation to enter decode step
        
        if eos_token_id is not None:
            if isinstance(eos_token_id, int):
                unfinished_sequences = unfinished_sequences.mul((next_tokens != eos_token_id).long())
            else:
                is_eos = torch.isin(next_tokens, torch.tensor(eos_token_id, device=device))
                unfinished_sequences = unfinished_sequences.mul((~is_eos).long())

        if unfinished_sequences.max() == 0 or stopping_criteria(input_ids, scores=None):
            logger.info(f"[HSOffload] Generation stopped at step {step_count}.")
            break
            
        runtime.begin_decode_step(step_count + 1)
        step_count += 1

    if runtime.is_decode():
        runtime.end_decode_step()

    return input_ids

@torch.no_grad()
def hs_sample(
    engine,
    model,
    input_ids: torch.Tensor,
    logits_processor: LogitsProcessorList,
    logits_warper: LogitsProcessorList,
    stopping_criteria: StoppingCriteriaList,
    pad_token_id: int,
    eos_token_id: int,
    model_kwargs: dict,
):
    """
    For HS Offload: Sample Loop (Top-K, Top-P, Temperature)
    """
    runtime = engine.hs_runtime
    device = input_ids.device
    
    unfinished_sequences = input_ids.new(input_ids.shape[0]).fill_(1)
    dummy_past = None 
    step_count = 0

    runtime.begin_prefill()
    
    while True:
        model_inputs = model.prepare_inputs_for_generation(
            input_ids, past_key_values=dummy_past, **model_kwargs
        )
        
        current_position_ids = model_inputs.get("position_ids")
        if dummy_past is None:
            runtime.position_ids_history = current_position_ids
        else:
            runtime.position_ids_history = torch.cat(
                [runtime.position_ids_history, current_position_ids], dim=1
            )

        outputs = model(**model_inputs, return_dict=True)
        
        if dummy_past is None:
            runtime.end_prefill()
        else:
            runtime.end_decode_step()
            
        next_token_logits = outputs.logits[:, -1, :]
        
        next_token_scores = logits_processor(input_ids, next_token_logits)
        next_token_scores = logits_warper(input_ids, next_token_scores)
        
        # Sample choose token
        probs = torch.nn.functional.softmax(next_token_scores, dim=-1)
        next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        
        if eos_token_id is not None:
            if pad_token_id is None:
                raise ValueError("If `eos_token_id` is defined, make sure that `pad_token_id` is defined.")
            next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        model_kwargs = _update_model_kwargs_for_hs_generation(model_kwargs)
        dummy_past = [True]
        
        if eos_token_id is not None:
            if isinstance(eos_token_id, int):
                unfinished_sequences = unfinished_sequences.mul((next_tokens != eos_token_id).long())
            else:
                is_eos = torch.isin(next_tokens, torch.tensor(eos_token_id, device=device))
                unfinished_sequences = unfinished_sequences.mul((~is_eos).long())

        if unfinished_sequences.max() == 0 or stopping_criteria(input_ids, scores=None):
            logger.info(f"[HSOffload] Generation stopped at step {step_count}.")
            break
            
        runtime.begin_decode_step(step_count + 1)
        step_count += 1

    if runtime.is_decode():
        runtime.end_decode_step()

    return input_ids

@torch.no_grad()
def hs_generate(engine, input_ids: torch.Tensor, attention_mask=None, **kwargs):
    if input_ids.size(0) != 1:
        raise NotImplementedError("[HSOffload] Currently only batch_size=1 is supported.")
        
    model = engine.module
    
    generation_config = GenerationConfig.from_model_config(model.config)
    generation_config.update(**kwargs)
    
    pad_token_id = generation_config.pad_token_id
    eos_token_id = generation_config.eos_token_id
    if pad_token_id is None and eos_token_id is not None:
        pad_token_id = eos_token_id if isinstance(eos_token_id, int) else eos_token_id[0]

    input_ids_seq_length = input_ids.shape[-1]
    has_default_max_length = kwargs.get("max_length") is None and generation_config.max_length is not None
    if has_default_max_length and generation_config.max_new_tokens is None:
        warnings.warn("Neither `max_length` nor `max_new_tokens` has been set, using default `max_length`.")
        
    if generation_config.max_new_tokens is not None:
        max_length = generation_config.max_new_tokens + input_ids_seq_length
    else:
        max_length = generation_config.max_length
        
    generation_config.max_length = max_length

    logits_processor = model._get_logits_processor(
        generation_config=generation_config,
        input_ids_seq_length=input_ids_seq_length,
        encoder_input_ids=input_ids, # Dummy
        prefix_allowed_tokens_fn=None,
        logits_processor=LogitsProcessorList()
    )
    
    stopping_criteria = model._get_stopping_criteria(
        generation_config=generation_config,
        stopping_criteria=StoppingCriteriaList()
    )

    model_kwargs = {
        "attention_mask": attention_mask,
        "use_cache": False,
    }

    is_greedy = not generation_config.do_sample
    
    if is_greedy:
        logger.info("[HSOffload] Using Greedy Search Mode")
        return hs_greedy_search(
            engine, model, input_ids, logits_processor, stopping_criteria, 
            pad_token_id, eos_token_id, model_kwargs
        )
    else:
        logger.info("[HSOffload] Using Sample Mode")
        logits_warper = model._get_logits_warper(generation_config)
        return hs_sample(
            engine, model, input_ids, logits_processor, logits_warper, stopping_criteria, 
            pad_token_id, eos_token_id, model_kwargs
        )