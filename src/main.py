import torch
import transformers
from llada.modeling_llada import LLaDAModelLM
from llada.configuration_llada import LLaDAConfig

model_name = "GSAI-ML/LLaDA-8B-Base"
config = LLaDAConfig.from_pretrained(model_name)

model = LLaDAModelLM.from_pretrained(
    model_name, 
    config=config, 
    torch_dtype=torch.bfloat16
).cuda()

print("Всё чётко, модель встала!")