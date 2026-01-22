import os
os.environ['HF_HOME'] = '/workspace/huggingface'
os.environ['HUGGINGFACE_HUB_CACHE'] = '/workspace/huggingface'

import torch
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt

from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
from tqdm.auto import tqdm

os.makedirs('dataset', exist_ok=True)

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
def generate(model, prompt, attention_mask=None, steps=128, gen_length=128, block_length=128, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336, logits_eos_inf=False, confidence_eos_eot_inf=False, sample_idx=0):
    '''
    Args:
        model: Mask predictor.
        prompt: A tensor of shape (1, L).
        steps: Sampling steps, less than or equal to gen_length.
        gen_length: Generated answer length.
        block_length: Block length, less than or equal to gen_length. If less than gen_length, it means using semi_autoregressive remasking.
        temperature: Categorical distribution sampling temperature.
        cfg_scale: Unsupervised classifier-free guidance scale.
        remasking: Remasking strategy. 'low_confidence' or 'random'.
        mask_id: The toke id of [MASK] is 126336.
        logits_eos_inf: Whether to set the logits of EOS token to -inf. See Appendix B.4 of LLaDA for details
        confidence_eos_eot_inf: Whether to set the confidence of EOS and EoT token to -inf. See Appendix B.4 of LLaDA for details
    '''
    B = prompt.shape[0] # Узнаем размер батча
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    if attention_mask is not None:
        attention_mask = torch.cat([attention_mask, torch.ones((prompt.shape[0], gen_length), dtype=attention_mask.dtype, device=model.device)], dim=-1)

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    trajectory_data = []
    prev_logits = None
    gen_slice = slice(prompt.shape[1], prompt.shape[1] + gen_length)

    pbar_steps = tqdm(total=steps, desc=f"   Sampling idx {sample_idx}", leave=False)

    for num_block in range(num_blocks):
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length:] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        
        temp_storage = {} 

        for i in range(steps):
            mask_index = (x == mask_id)
            
            outputs = model(x, attention_mask=attention_mask, output_hidden_states=True)
            logits = outputs.logits
            hidden_states = outputs.hidden_states[-1]

            dataset_gen = True
            if dataset_gen and i == 90:
                mask_at_90 = (x == mask_id)
                k_save = 4096
                l_val, l_ind = torch.topk(logits.float(), k=k_save, dim=-1)
                temp_storage['input'] = {
                    'hidden': hidden_states.detach().cpu().to(torch.bfloat16), 
                    'l_val': l_val.detach().cpu().to(torch.float16),
                    'l_ind': l_ind.detach().cpu().to(torch.int32),
                    'mask': mask_at_90.cpu()
                }
            
            if dataset_gen and i == 110 and 'input' in temp_storage:
                target_val, target_ind = torch.topk(logits.float(), k=4096, dim=-1)
                target_val = target_val.detach().cpu()
                target_ind = target_ind.detach().cpu()
                
                for b in range(B):
                    data_to_save = {
                        'h_t': temp_storage['input']['hidden'][b].to(torch.bfloat16),
                        'l_t_val': temp_storage['input']['l_val'][b].to(torch.float16),
                        'l_t_ind': temp_storage['input']['l_ind'][b].to(torch.int32),
                        'target_l_val': target_val[b].to(torch.float16),
                        'target_l_ind': target_ind[b].to(torch.int32),
                        'mask': temp_storage['input']['mask'][b]
                    }
                    actual_idx = sample_idx + b
                    filename = f"dataset/sample_{actual_idx}_{i}.pt"
                    torch.save(data_to_save, filename)
                
                del temp_storage['input']

            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                if attention_mask is not None:
                    attention_mask_ = torch.cat([attention_mask, attention_mask], dim=0)
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)


            if logits_eos_inf:
                logits[:, :, 126081] = -torch.inf

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1) # b, l
            
            if confidence_eos_eot_inf:
                logits_with_noise[:, :, 126081] = logits[:, :, 126348] = -torch.inf

            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1) # b, l
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(B):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]
            pbar_steps.update(1)
    pbar_steps.close() 
    return x, trajectory_data

def visualize(all_trajectories):
    # --- АНАЛИЗ ---
    # Построим график средней энтропии по всем 100 примерам
    plt.figure(figsize=(10, 6))
    
    # Собираем данные для графиков
    for traj in all_trajectories:
        entropies = [s['entropy'] for s in traj]
        plt.plot(entropies, color='blue', alpha=0.1) # Траектория каждого примера полупрозрачно
     # Средняя линия
    mean_entropy = np.mean([[s['entropy'] for s in t] for t in all_trajectories], axis=0)
    plt.plot(mean_entropy, color='red', linewidth=2, label='Mean Entropy')
    
    plt.title("Entropy Dynamics (100 prompts)")
    plt.xlabel("Step")
    plt.ylabel("Entropy")
    plt.legend()
    plt.savefig("entropy_trajectory.png")
    print("Plot saved to entropy_trajectory.png")

    # То же самое для Cosine Similarity (скорость изменения)
    plt.figure(figsize=(10, 6))
    for traj in all_trajectories:
        sims = [s['cos_sim'] for s in traj]
        plt.plot(sims, color='green', alpha=0.1)
    
    mean_sim = np.mean([[s['cos_sim'] for s in t] for t in all_trajectories], axis=0)
    plt.plot(mean_sim, color='black', linewidth=2, label='Mean Cosine Similarity')
    plt.title("Cosine Similarity Velocity (100 prompts)")
    plt.savefig("velocity_trajectory.png")
    print("Plot saved to velocity_trajectory.png")

    # --- ГРАФИК РАЗРЕЖЕННОСТИ (K-Sparsity) ---
    plt.figure(figsize=(10, 6))
    
    # Собираем данные
    steps_range = range(len(all_trajectories[0]))
    
    # Рисуем k_999 (как более консервативную метрику)
    for traj in all_trajectories:
        k_vals = [s['k_999'] for s in traj]
        plt.plot(steps_range, k_vals, color='orange', alpha=0.1)
    
    mean_k_99 = np.mean([[s['k_99'] for s in t] for t in all_trajectories], axis=0)
    mean_k_999 = np.mean([[s['k_999'] for s in t] for t in all_trajectories], axis=0)
    
    plt.plot(steps_range, mean_k_99, color='red', linewidth=2, label='Mean K for 99% coverage')
    plt.plot(steps_range, mean_k_999, color='darkorange', linewidth=2, label='Mean K for 99.9% coverage')
    
    plt.yscale('log') # Логарифмическая шкала, так как K в начале может быть огромным
    plt.title("Logit Sparsity Dynamics (Top-K required to cover Probability)")
    plt.xlabel("Step")
    plt.ylabel("Number of Tokens (K) - Log Scale")
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.legend()
    plt.savefig("k_sparsity_trajectory.png")
    print("Plot saved to k_sparsity_trajectory.png")


def main():
    device = 'cuda'
    batch_size = 8

    model = AutoModel.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True, 
    torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True)
    
    # The LLaDA architecture theoretically supports both left-padding and right-padding. 
    # However, the sampling code implementation is simpler with left-padding.
    if tokenizer.padding_side != 'left':
        tokenizer.padding_side = 'left'

    # If the padding ID equals the mask ID, you need to modify our generate function to achieve correct inference.
    assert tokenizer.pad_token_id != 126336

    dataset = load_dataset("tatsu-lab/alpaca", split='train', trust_remote_code=True)
    raw_prompts = dataset['instruction'][:10000] 

    formatted_prompts = [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False) 
        for p in raw_prompts
    ]
    
    all_trajectories = []

    with tqdm(total=len(formatted_prompts), desc="Overall Progress") as pbar:
        for i in range(0, len(formatted_prompts), batch_size):
            batch_texts = formatted_prompts[i : i + batch_size]
            
            encoded = tokenizer(batch_texts, return_tensors="pt", padding=True).to(device)
            
            _, _ = generate(
                model, 
                encoded['input_ids'], 
                encoded['attention_mask'], 
                steps=128, 
                gen_length=128, 
                block_length=128, 
                sample_idx=i
            )
        
            pbar.update(len(batch_texts))
    
    #visualize(all_trajectories)
   
if __name__ == '__main__':
    main()
