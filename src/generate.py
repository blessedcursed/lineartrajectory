import os
os.environ['HF_HOME'] = '/workspace/huggingface'
os.environ['HUGGINGFACE_HUB_CACHE'] = '/workspace/huggingface'

import torch
import numpy as np
import torch.nn.functional as F

from transformers import AutoTokenizer
from llada.modeling_llada import LLaDAModelLM
from llada.configuration_llada import LLaDAConfig
from Levenshtein import distance as lev_dist
from visualizer import plot_jump_statistics
from judge import LLMAsAJudge


def add_gumbel_noise(logits, temperature):
    '''
    The Gumbel max is a method for sampling categorical distributions.
    According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves perplexity score but reduces generation quality.
    Thus, we use float64.
    '''
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index, steps):
    '''
    In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
    Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
    the expected number of tokens transitioned at each step should be consistent.

    This function is designed to precompute the number of tokens that need to be transitioned at each step.
    '''
    mask_num = mask_index.sum(dim=1, keepdim=True)

    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1

    return num_transfer_tokens


@ torch.no_grad()
def generate(model, prompt, attention_mask=None, steps=128, gen_length=128, block_length=128, temperature=0.5,
             cfg_scale=0., remasking='low_confidence', mask_id=126336, logits_eos_inf=False, confidence_eos_eot_inf=False):
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    if attention_mask is not None:
        attention_mask = torch.cat([attention_mask, torch.ones((prompt.shape[0], gen_length), dtype=attention_mask.dtype, device=model.device)], dim=-1)
    
    prompt_index = (x != mask_id)
    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps = steps // num_blocks

    logits_100 = None
    logits_110 = None
    
    # --- STATS COLLECTION ---
    projected_tokens = None
    projected_logits_final = None
    stats = {}

    for num_block in range(num_blocks):
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length:] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        for i in range(steps):
            mask_index = (x == mask_id)
            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                if attention_mask is not None:
                    attention_mask_ = torch.cat([attention_mask, attention_mask], dim=0)
                logits = model(x_, attention_mask=attention_mask_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x, attention_mask=attention_mask).logits

            current_logits = logits.detach().float()

            if i == 100:
                logits_100 = current_logits
            
            if i == 110:
                logits_110 = current_logits
                delta = (logits_110 - logits_100) / 10
                # Экстраполируем до конца текущего блока (steps-1)
                projected_logits_final = logits_110 + (delta * (steps - 1 - 110))
                projected_tokens = torch.argmax(projected_logits_final, dim=-1)

            if logits_eos_inf:
                logits[:, :, 126081] = -torch.inf

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)
            
            if confidence_eos_eot_inf:
                logits_with_noise[:, :, 126081] = logits[:, :, 126348] = -torch.inf

            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf
            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]

    # --- FINAL METRICS CALCULATION ---
    if projected_tokens is not None:
        # Срез только по сгенерированной части
        gen_slice = slice(prompt.shape[1], None)
        
        # 1. Насколько токены в прыжке совпали с финалом
        overlap = (x[:, gen_slice] == projected_tokens[:, gen_slice]).float().mean().item()
        
        # 2. Косинусное сходство между предсказанными логитами и финальными
        final_logits = logits.detach().float()
        cos_sim = F.cosine_similarity(
            projected_logits_final[:, gen_slice].flatten(), 
            final_logits[:, gen_slice].flatten(), 
            dim=0
        ).item()

        lev_distances = []
        for b in range(x.shape[0]):
            ref = x[b, gen_slice].tolist()
            hyp = projected_tokens[b, gen_slice].tolist()
            # Превращаем в строку для lev_dist или используем список
            d = lev_dist(str(ref), str(hyp)) / max(len(ref), 1)
            lev_distances.append(d)
        avg_lev = sum(lev_distances) / len(lev_distances)
        
        stats = {
            'token_overlap': overlap * 100,
            'logit_cosine': cos_sim,
            'edit_dist_normalized': avg_lev
        }

    return x, stats, projected_tokens


def main():
    device = 'cuda'

    model_name = "GSAI-ML/LLaDA-8B-Base"
    config = LLaDAConfig.from_pretrained(model_name)

    model = LLaDAModelLM.from_pretrained(
        model_name, 
        config=config, 
        torch_dtype=torch.bfloat16
    ).cuda()
    tokenizer = AutoTokenizer.from_pretrained('GSAI-ML/LLaDA-8B-Base', trust_remote_code=True)

    judge_config = {
        "id": "Qwen/Qwen3-30B-A3B-Instruct-2507", 
        "4bit": True 
    }    
    judge = LLMAsAJudge(judge_config["id"], use_4bit=judge_config["4bit"])

    # The LLaDA architecture theoretically supports both left-padding and right-padding. 
    # However, the sampling code implementation is simpler with left-padding.
    if tokenizer.padding_side != 'left':
        tokenizer.padding_side = 'left'

    # If the padding ID equals the mask ID, you need to modify our generate function to achieve correct inference.
    assert tokenizer.pad_token_id != 126336

    prompts = [
    "October 12th, 1924. My dear Arthur, if you are reading this, it means I have failed to return from the marshes. The things I witnessed beneath the ruins of the Blackwood estate are not meant for human eyes.",
    "The lighthouse on Inglemuoth rock had been dark for forty years, yet last night, sailors reported a pulsing green glow emanating not from the lamp, but from the depths of the stone foundation itself.",
    ]

    encoded_outputs = tokenizer(
        prompts,
        add_special_tokens=False,
        padding=True,
        return_tensors="pt"
    )
    input_ids = encoded_outputs['input_ids'].to(device)
    attention_mask = encoded_outputs['attention_mask'].to(device)

     # 3. ГЕНЕРАЦИЯ (теперь возвращает и прогноз тоже)
    out_ids, stats, proj_ids = generate(
        model, input_ids, attention_mask, 
        steps=128, gen_length=128, block_length=128, 
        temperature=0.5, cfg_scale=1.5, remasking='low_confidence'
    )   

    # 4. ДЕКОДИРОВАНИЕ
    # Срезаем промпт, чтобы оценивать только сгенерированное
    final_texts = tokenizer.batch_decode(out_ids[:, input_ids.shape[1]:], skip_special_tokens=True)
    projected_texts = tokenizer.batch_decode(proj_ids[:, input_ids.shape[1]:], skip_special_tokens=True)

    # 5. СУДЕЙСТВО
    judge_scores = []
    print("\n--- JUDGE EVALUATION ---")
    for i in range(len(prompts)):
        score, reason = judge.evaluate_extrapolation(prompts[i], projected_texts[i], final_texts[i])
        judge_scores.append(score)
        print(f"Sample {i} | Semantic Score: {score}/100")
        print(f"Reason: {reason.strip()}\n")

    # Добавляем средний балл судьи в общие статы
    stats['avg_semantic_match'] = sum(judge_scores) / len(judge_scores)
    
    print(f"Final Stats: {stats}")
    plot_jump_statistics([stats])

if __name__ == '__main__':
    main()