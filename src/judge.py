import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

class LLMAsAJudge:
    def __init__(self, model_id, use_4bit=True):
        """
        model_id: путь к модели на HF (например, "meta-llama/Meta-Llama-3.1-70B-Instruct")
        use_4bit: если True, юзаем квантование (обязательно для 70B на одной карте)
        """
        self.model_id = model_id
        print(f"--- Loading Judge Model: {model_id} (4bit={use_4bit}) ---")
        
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        ) if use_4bit else None

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )

    def evaluate_extrapolation(self, prompt_context, prediction_text, final_text):
        judge_prompt = f"""You are an expert linguistic critic.
Task: Compare a PREDICTION of a text and the FINAL version of that text.
Context of the story: {prompt_context}

The PREDICTION was made mid-process. It might have slight token errors, but you must check if the SEMANTIC MEANING and the INTENTION are the same.

PREDICTION: "{prediction_text}"
FINAL VERSION: "{final_text}"

Compare them. If the prediction correctly guessed the "meaning" of the final text (even using different words like 'symbols' vs 'characters'), give a high score.

Output format:
Reasoning: <your short analysis>
Score: [[score]]

Score from 0 to 100.
"""
        messages = [{"role": "user", "content": judge_prompt}]
        
        input_ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)

        outputs = self.model.generate(
            input_ids, 
            max_new_tokens=200, 
            temperature=0.1 
        )
        
        response = self.tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=True)
        
        score_match = re.search(r"\[\[(\d+)\]\]", response)
        score = int(score_match.group(1)) if score_match else 0
        
        return score, response