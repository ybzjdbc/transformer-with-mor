import torch 
import numpy as np
from transformer import Transformer
from transformers import AutoTokenizer

model = Transformer()
tokenizer = AutoTokenizer.from_pretrained(r"C:\Users\Administrator\Desktop\model_multilanguage")

model.load_state_dict(torch.load("transformer_model.pth"))

encode_inputs = tokenizer('Dieser Frühstück schmeckt sehr gut.',return_tensors='pt')['input_ids']

results,vecs = model.test_forward(encode_inputs,return_vecs=True)

print(tokenizer.decode(results[0]))
print('*'*100)
print(vecs)