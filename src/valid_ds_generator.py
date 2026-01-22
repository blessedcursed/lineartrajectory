import torch

def inspect_sample(file_path):
    print(f"--- Inspecting: {file_path} ---")
    
    # 1. Загрузка
    try:
        data = torch.load(file_path, map_location='cpu')
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    # 2. Проверка ключей
    expected_keys = ['h_t', 'l_t_val', 'l_t_ind', 'target_l_val', 'target_l_ind', 'mask']
    for key in expected_keys:
        if key in data:
            tensor = data[key]
            # Выводим инфу: Форма, Тип данных, есть ли NaN (на всякий случай)
            nan_check = ""
            if tensor.is_floating_point():
                if torch.isnan(tensor).any():
                    nan_check = " | [WARNING: HAS NaNs!]"
            
            print(f"Key: {key:12} | Shape: {str(tensor.shape):20} | Dtype: {tensor.dtype}{nan_check}")
        else:
            print(f"Key: {key:12} | [MISSING!]")

    # 3. Логическая проверка
    print("\n--- Logic Check ---")
    
    # Проверка маски: сколько токенов мы реально будем учить?
    mask = data['mask']
    masked_count = mask.sum().item()
    total_count = mask.numel()
    print(f"Masked tokens: {masked_count} / {total_count} ({masked_count/total_count*100:.1f}%)")

    # Проверка значений логитов (не превратились ли они в нули?)
    print(f"Input Logits  (mean val): {data['l_t_val'].mean().item():.4f}")
    print(f"Target Logits (mean val): {data['target_l_val'].mean().item():.4f}")

    # Сравнение индексов: поменялся ли Top-1 за 20 шагов?
    # Берем первый токен под маской
    if masked_count > 0:
        # Находим индексы маскированных токенов
        masked_indices = torch.where(mask.flatten())[0]
        idx = masked_indices[0] # берем первый попавшийся маскированный токен
        
        # Разворачиваем индексы логитов в плоский вид для простоты
        in_top1 = data['l_t_ind'].view(-1, data['l_t_ind'].shape[-1])[idx, 0].item()
        out_top1 = data['target_l_ind'].view(-1, data['target_l_ind'].shape[-1])[idx, 0].item()
        
        print(f"Sample token check at flat_idx {idx}:")
        print(f"  Step 90 Top-1 ID: {in_top1}")
        print(f"  Step 110 Top-1 ID: {out_top1}")
        if in_top1 == out_top1:
            print("  Status: Token ID preserved (Confidence grew)")
        else:
            print("  Status: Token ID changed (Model corrected itself)")

# Запуск
inspect_sample('dataset/sample_0_110.pt')