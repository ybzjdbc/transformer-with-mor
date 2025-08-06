import torch
import numpy as np
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
import tqdm
import argparse

# 1. 设计transformer模型
vocal_size = 119547

def create_src_mask(input,padding_idx=0):
    src_mask = (input != padding_idx).unsqueeze(1).unsqueeze(2)
    
    return src_mask

def create_tgt_mask(input,padding_idx=0):
    seq_len = input.size(1)

    mask1 = torch.tril(torch.ones(seq_len,seq_len)).unsqueeze(0).unsqueeze(0).bool().to(device)

    mask2 = create_src_mask(input,padding_idx)

    tgt_mask = mask1 & mask2

    return tgt_mask

def create_decode_labels(decode_inputs):
    # print(decode_inputs)
    # print(decode_inputs.shape)
    decode_words = decode_inputs

    decode_inputs = decode_words[:,:-1]
    decode_labels = decode_words[:,1:]

    return decode_inputs,decode_labels

class PositionEncode(nn.Module):
    def __init__(self):
        super().__init__()
        max_seq_length = 500
        pos_encode = torch.zeros(max_seq_length,512)

        pos_d1 = torch.arange(0,max_seq_length).unsqueeze(1)
        pos_d2 = torch.exp(-torch.log(torch.tensor(10000.0))/512 * torch.arange(0,512,2).float())

        pos_base = pos_d1 * pos_d2

        pos_encode[:,0::2] = torch.sin(pos_base)
        pos_encode[:,1::2] = torch.cos(pos_base)

        self.register_buffer('pos_encode',pos_encode.unsqueeze(0))

    def forward(self,input):
        seq = input.size(1)
        return input + self.pos_encode[:,:seq]

class MultiHeadAttention_ED(nn.Module):
    def __init__(self):
        super().__init__()
        self.drop = nn.Dropout()
        self.norm1 = nn.LayerNorm(512)

    def forward(self,inputs,q,k,v,src_mask=None,tgt_mask=None,return_scores=False,past_kv=None): 
        q_bsz,q_seq,_ = q.size()
        kv_bsz,kv_seq,_ = k.size()
        q = q.view(q_bsz,q_seq,8,64).transpose(1,2)
        if past_kv is not None:
            # 如果有缓存，拼接新计算的K和V与缓存
            past_k, past_v = past_kv
            k = k.view(kv_bsz, kv_seq, 8,64).transpose(1, 2)
            v = v.view(kv_bsz, kv_seq, 8,64).transpose(1, 2)
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
            kv_seq = k.size(2)  
        else:
            k = k.view(kv_bsz, kv_seq, 8,64).transpose(1, 2)
            v = v.view(kv_bsz, kv_seq, 8,64).transpose(1, 2)

        scores = q @ k.transpose(-1,-2) / torch.sqrt(torch.tensor(64))
        
        if src_mask is not None:
            scores = scores.masked_fill(src_mask == False,-1e9)
        if tgt_mask is not None:
            scores = scores.masked_fill(tgt_mask == False,-1e9)

        scores = nn.Softmax(dim=-1)(scores)
        
        o = scores @ v
        o = o.transpose(1,2).contiguous().view(q_bsz,q_seq,512)

        current_kv = (k,v)
        if return_scores:
            return self.norm1(inputs + self.drop(o)),scores,current_kv
        else:
            return self.norm1(inputs + self.drop(o)),current_kv

class FFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(512,128)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(128,512)
        self.norm2= nn.LayerNorm(512)
        self.drop =nn.Dropout()

    def forward(self,inputs):
        inputs_src = inputs
        inputs = self.linear1(inputs)
        inputs = self.relu(inputs)
        inputs = self.linear2(inputs)
        return self.norm2(inputs_src + self.drop(inputs))

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_q = nn.Linear(512,512)
        self.w_k = nn.Linear(512,512)
        self.w_v = nn.Linear(512,512)
        self.multiheadattention = MultiHeadAttention_ED()
        self.ffn = FFN()

    def forward(self,encode_inputs,src_mask,return_scores=False):
        q = self.w_q(encode_inputs)
        k = self.w_k(encode_inputs)
        v = self.w_v(encode_inputs)

        if return_scores:
            encode_inputs,scores,_ = self.multiheadattention.forward(encode_inputs,q,k,v,src_mask=src_mask,return_scores=return_scores)
        else:
            encode_inputs,_ = self.multiheadattention.forward(encode_inputs,q,k,v,src_mask=src_mask,return_scores=return_scores)
        encode_inputs = self.ffn.forward(encode_inputs)
        if return_scores:
            return encode_inputs,scores
        else:
            return encode_inputs

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_q = nn.Linear(512,512)
        self.w_k = nn.Linear(512,512)
        self.w_v = nn.Linear(512,512)
        self.multiheadattention = MultiHeadAttention_ED()
        self.ffn = FFN()
        self.classifer = nn.Linear(512,vocal_size)

    def forward(self,past_kv=None,encoded_words=None,decode_inputs=None,tgt_mask=None,src_mask=None,LAST=False,return_scores=False):
        if past_kv is None:
            past_self_kv = None
        else:
            past_self_kv = past_kv  #其实past_cross_kv是保持不变的，但是这里不爱改了

        q = self.w_q(decode_inputs)
        k = self.w_k(decode_inputs)
        v = self.w_v(decode_inputs)
        if encoded_words is not None:
            k2 = self.w_k(encoded_words)
            v2 = self.w_v(encoded_words)

        if return_scores:
            decode_self_o,scores2,current_self_kv = self.multiheadattention.forward(decode_inputs,q,k,v,tgt_mask=tgt_mask,return_scores=return_scores,past_kv=past_self_kv)
            decode_o,scores3,_ =self.multiheadattention.forward(decode_self_o,q,k2,v2,src_mask=src_mask,return_scores=return_scores)
        else:
            decode_self_o,current_self_kv = self.multiheadattention.forward(decode_inputs,q,k,v,tgt_mask=tgt_mask,return_scores=return_scores,past_kv=past_self_kv)
            decode_o,_ = self.multiheadattention.forward(decode_self_o,q,k2,v2,src_mask=src_mask,return_scores=return_scores)
        decode_o = self.ffn(decode_o)

        new_past_kv = current_self_kv

        if LAST and return_scores:
            return decode_o,self.classifer(decode_o),scores2,scores3,new_past_kv
        elif LAST and not return_scores:  #return_scores只可能发生在LAST的这一前提下
            return decode_o,self.classifer(decode_o),new_past_kv
        else:
            return decode_o,new_past_kv  #不需要进行softmax,在计算损失函数的时候会进行softmax的

def postprocess(decode_inputs):
    bsz,seq = decode_inputs.size()

    indices = torch.full((bsz,),seq+1)
    for i in range(bsz):
        indice = (decode_inputs[i] == 102).nonzero()
        if indice.numel() > 0:
            indices[i] = indice[0]

    positions_id = torch.arange(0,seq).expand(bsz,seq)

    mask = positions_id <= indices.unsqueeze(1)  # 所以这里的mask是不是tensor呢

    return decode_inputs * mask.to(torch.int64)

class Router(nn.Module):
    def __init__(self,hidden_dim=512):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.router = nn.Linear(hidden_dim,1)
        self.activation = nn.Sigmoid()

    def forward(self,inputs_token):
        norm_inputs_token = torch.norm(inputs_token,dim=-1,p=2) #(bsz,seq)
        zero_mask = (norm_inputs_token < 1e-6)

        scores = self.router(inputs_token)
        scores = self.activation(scores)
        return scores * (~zero_mask).float().unsqueeze(-1)

class Transformer(nn.Module):
    def __init__(self,padding_idx=0,num_layers=8):
        super().__init__()
        self.padding_idx = padding_idx
        self.num_layers =num_layers

        self.embed = nn.Embedding(vocal_size,512,padding_idx=padding_idx)
        self.position_encode = PositionEncode()
        # self.encoders = nn.ModuleList([Encoder() for _ in range(num_layers)])
        # self.decoders = nn.ModuleList([Decoder() for _ in range(num_layers)])
        self.encoders = nn.ModuleList()
        self.encoders.append(Encoder())
        shared1_encoder = Encoder()
        shared2_encoder = Encoder()
        shared3_encoder = Encoder()
        self.encoders.append(shared1_encoder)
        self.encoders.append(shared2_encoder)
        self.encoders.append(shared3_encoder)
        self.encoders.append(shared1_encoder)
        self.encoders.append(shared2_encoder)
        self.encoders.append(shared3_encoder)
        self.encoders.append(Encoder())

        self.decoders = nn.ModuleList()
        self.decoders.append(Decoder())
        shared1_decoder = Decoder()
        shared2_decoder = Decoder()
        shared3_decoder = Decoder()
        self.decoders.append(shared1_decoder)
        self.decoders.append(shared2_decoder)
        self.decoders.append(shared3_decoder)
        self.decoders.append(shared1_decoder)
        self.decoders.append(shared2_decoder)
        self.decoders.append(shared3_decoder)
        self.decoders.append(Decoder())

        self.router = Router()
        self.auxiliary_loss = nn.BCEWithLogitsLoss()

        self.classifier = nn.Linear(512,vocal_size)

    def train_forward(self, encode_inputs, decode_inputs):
        src_mask_origin = create_src_mask(encode_inputs, self.padding_idx)
        src_mask = src_mask_origin
        decode_inputs, decode_labels = create_decode_labels(decode_inputs)
        tgt_mask = create_tgt_mask(decode_inputs, self.padding_idx)
        src_mask_2 = create_src_mask(decode_inputs)
        src_mask_2 =  src_mask_2.squeeze(1).squeeze(1).unsqueeze(-1).float()

        encode_inputs = self.embed(encode_inputs)
        decode_inputs = self.embed(decode_inputs)

        encode_inputs = self.position_encode(encode_inputs)
        decode_inputs = self.position_encode(decode_inputs)

        total_aux_loss = 0

        # 编码器层
        encode_hidden = encode_inputs
        encode_hidden = encode_hidden * src_mask.squeeze(1).squeeze(1).float().unsqueeze(-1)
        bsz,seq,emb_dim = encode_hidden.size()
        encode_hidden_results = torch.zeros((bsz,seq,emb_dim),device="cuda:0")

        beta = [0.03,0.05]
        j = 0

        for i,encoder in enumerate(self.encoders):
            if i==1 or i==4:
                scores = self.router(encode_hidden).squeeze(-1)
                threshold = torch.quantile(scores,beta[j],dim=-1,keepdim=True)
                keep_mask = (scores > threshold).unsqueeze(-1).float()  #使用.float()保证结果是0./1.而非bool型
                save_mask = 1 - keep_mask

                aux_target = keep_mask.squeeze(-1).float()
                aux_loss = self.auxiliary_loss(scores,aux_target)
                total_aux_loss += aux_loss

                encode_hidden_results_new = encode_hidden * save_mask
                encode_hidden_results  += encode_hidden_results_new

                # 将keep_mask的形状从(bsz, seq, 1)调整为(bsz, 1, 1, seq)，与src_mask对齐
                keep_mask_aligned = keep_mask.permute(0, 2, 1).unsqueeze(1)  
                src_mask = src_mask.float() * keep_mask_aligned  
                src_mask = src_mask.bool()  
                
                encode_hidden = encode_hidden * keep_mask

                encode_hidden = encoder(encode_hidden,src_mask)

                j += 1
            else:
                encode_hidden = encoder(encode_hidden,src_mask)

        encode_hidden_results += encode_hidden
        encode_hidden = encode_hidden_results 

        # 解码器层
        decode_hidden = decode_inputs
        decode_hidden = decode_hidden * src_mask_2
        bsz,seq,emb_dim = decode_hidden.size()
        decode_hidden_results = torch.zeros((bsz,seq,emb_dim),device="cuda:0")

        beta = [0.03,0.05]
        j = 0

        for i,decoder in enumerate(self.decoders[:-1]):
            if i==1 or i==4:
                scores = self.router(decode_hidden).squeeze(-1)
                threshold = torch.quantile(scores,beta[j],dim=-1,keepdim=True)
                keep_mask = (scores > threshold).unsqueeze(-1).float()
                save_mask = 1 - keep_mask

                aux_target = keep_mask.squeeze(-1).float()
                aux_loss = self.auxiliary_loss(scores,aux_target)
                total_aux_loss += aux_loss

                decode_hidden_results_new = decode_hidden * save_mask
                decode_hidden_results += decode_hidden_results_new

                # 修改tgt_mask使得被save掉的token不再受到关注
                keep_mask_aligned = keep_mask.permute(0,2,1).unsqueeze(1) #(bsz,1,1,seq)
                tgt_mask = tgt_mask.float() * keep_mask_aligned
                tgt_mask = tgt_mask.bool()

                decode_hidden = decode_hidden * keep_mask

                decode_hidden,_ = decoder(
                    encoded_words = encode_hidden,
                    decode_inputs = decode_hidden,
                    tgt_mask = tgt_mask,
                    src_mask = src_mask_origin
                )

                j += 1
            else:
                decode_hidden,_ = decoder(
                    encoded_words = encode_hidden,
                    decode_inputs = decode_hidden,
                    tgt_mask = tgt_mask,
                    src_mask = src_mask_origin
                )

        # 最后一层解码器
        decode_hidden , decode_vocal_results,_ = self.decoders[-1](
            encoded_words=encode_hidden, decode_inputs=decode_hidden, tgt_mask=tgt_mask, src_mask=src_mask, LAST=True
        )

        decode_hidden_results += decode_hidden
        decode_vocal_results_ = self.classifier(decode_hidden_results)

        return decode_vocal_results_, decode_labels,total_aux_loss

    def test_forward(self,encode_inputs,return_vecs=False,return_scores=False):
        bsz = encode_inputs.size(0)
        max_seq_length = 50
        
        results = torch.zeros(bsz,max_seq_length)  # 0刚好就是padding的idx

        if return_vecs:
            vecs = []
        if return_scores:
            scores = []
        
        decode_inputs = torch.zeros(bsz,1,dtype=torch.long)
        decode_inputs = decode_inputs.fill_(101)
        
        src_mask = create_src_mask(encode_inputs,self.padding_idx)
        src_mask_origin = src_mask
        encode_inputs = self.embed(encode_inputs)
        encode_inputs = self.position_encode(encode_inputs)
        encode_hidden = encode_inputs

        encode_hidden = encode_hidden * src_mask.squeeze(1).squeeze(1).float().unsqueeze(-1)
        bsz,seq,emb_dim = encode_hidden.size()
        encode_hidden_results = torch.zeros((bsz,seq,emb_dim))

        beta = [0.03,0.05]
        j = 0

        for i,encoder in enumerate(self.encoders):
            if i==1 or i==4:
                scores = self.router(encode_hidden).squeeze(-1)
                threshold = torch.quantile(scores,beta[j],dim=-1,keepdim=True)
                keep_mask = (scores > threshold).unsqueeze(-1).float()  #使用.float()保证结果是0./1.而非bool型
                save_mask = 1 - keep_mask

                encode_hidden_results_new = encode_hidden * save_mask
                encode_hidden_results  += encode_hidden_results_new

                # 将keep_mask的形状从(bsz, seq, 1)调整为(bsz, 1, 1, seq)，与src_mask对齐
                keep_mask_aligned = keep_mask.permute(0, 2, 1).unsqueeze(1)  
                src_mask = src_mask.float() * keep_mask_aligned  
                src_mask = src_mask.bool()  
                
                encode_hidden = encode_hidden * keep_mask

                encode_hidden = encoder(encode_hidden,src_mask)

                j += 1
            else:
                encode_hidden = encoder(encode_hidden,src_mask)

        encode_hidden_results += encode_hidden 

        if return_vecs:
            vecs.append(encode_hidden_results)

        layer_past_kvs = [None for _ in range(4)]  # 使用 “按递归层级缓存”策略
        decode_hidden_all_words = [None for _ in range(5)]

        for i in range(max_seq_length):
            decode_words = decode_inputs

            decode_words_inputs = self.embed(decode_inputs)  
            decode_hidden = self.position_encode(decode_words_inputs)  #如果只是传最后一列的进去位置编码就得不到位置信息了
            decode_hidden = decode_hidden[:,-1:]

            new_layer_past_kvs = []
            if i == 0:
                decode_hidden_all_words[0] = decode_hidden
            else:
                decode_hidden_all_words[0] = torch.cat([decode_hidden_all_words[0],decode_hidden],dim=1)

            for layer_idx,decoder in enumerate(self.decoders):
                if layer_idx < self.num_layers-1:
                    if layer_idx==1 or layer_idx==4:
                        if layer_idx==1:
                            if i==0:
                                tgt_mask = None
                            else:
                                scores = self.router(decode_hidden_all_words[1]).squeeze(-1)
                                threshold = torch.quantile(scores,0.03,dim=-1,keepdim=True)
                                keep_mask = (scores > threshold).unsqueeze(-1).float()  # (bsz,seq,1)
                                # 创建一个tgt_mask来控制注意力的交互(bsz,1,seq1=1,seq2)
                                tgt_mask = keep_mask.permute(0,2,1).unsqueeze(1).bool()
                                # 补一下维度
                                mask = torch.full((bsz,1,1,1),True,dtype=torch.bool)
                                tgt_mask = torch.cat([tgt_mask,mask],dim=-1)
                                decode_hidden_all_words_next = decode_hidden_all_words[2] * keep_mask

                            decode_hidden,past_kv = decoder(
                                encoded_words = encode_hidden_results,
                                decode_inputs = decode_hidden,
                                src_mask = src_mask_origin,
                                past_kv = layer_past_kvs[1],
                                tgt_mask = tgt_mask
                            )
                            new_layer_past_kvs.append(past_kv)
                            decode_hidden_2 = decode_hidden
                        else:
                            if i == 0:
                                tgt_mask = None
                            else:
                                scores = self.router(decode_hidden_all_words_next).squeeze(-1)
                                threshold = torch.quantile(scores,0.05,dim=-1,keepdim=True)
                                keep_mask = (scores > threshold).unsqueeze(-1).float()  # (bsz,seq,1)
                                # 创建一个tgt_mask来控制注意力的交互(bsz,1,seq1=1,seq2)
                                tgt_mask = keep_mask.permute(0,2,1).unsqueeze(1).bool()
                                # 补一下维度
                                mask = torch.full((bsz,1,1,1),True,dtype=torch.bool)
                                tgt_mask = torch.cat([tgt_mask,mask],dim=-1)

                            decode_hidden,past_kv = decoder(
                                encoded_words = encode_hidden_results,
                                decode_inputs = decode_hidden,
                                src_mask = src_mask_origin,
                                past_kv = layer_past_kvs[2],
                                tgt_mask = tgt_mask
                            )
                            new_layer_past_kvs.append(past_kv)
                            decode_hidden_3 = decode_hidden

                    elif layer_idx==0:
                        decode_hidden,past_kv = decoder(
                            encoded_words = encode_hidden_results,
                            decode_inputs = decode_hidden,
                            src_mask = src_mask_origin,
                            past_kv = layer_past_kvs[0]
                        )
                        new_layer_past_kvs.append(past_kv)
                        decode_hidden_1 =decode_hidden

                    elif layer_idx in [2,3]:
                        decode_hidden,past_kv = decoder(
                            encoded_words = encode_hidden_results,
                            decode_inputs = decode_hidden,
                            src_mask = src_mask_origin,
                            past_kv = layer_past_kvs[1],
                            tgt_mask = tgt_mask
                        )

                    else:
                        decode_hidden,past_kv = decoder(
                            encoded_words = encode_hidden_results,
                            decode_inputs = decode_hidden,
                            src_mask = src_mask_origin,
                            past_kv = layer_past_kvs[2],
                            tgt_mask =tgt_mask
                        )
                else:
                    if return_scores:
                        decode_hidden,decode_vocal_results,scores2,scores3,past_kv = decoder(past_kv=layer_past_kvs[3],return_scores=True,encoded_words=encode_hidden_results,decode_inputs=decode_hidden,src_mask=src_mask_origin,LAST=True)
                        scores.append(scores2)
                        scores.append(scores3)
                    else:
                        decode_hidden,decode_vocal_results,past_kv = decoder(past_kv=layer_past_kvs[3],encoded_words=encode_hidden_results,decode_inputs=decode_hidden,src_mask=src_mask_origin,LAST=True)
                    decode_hidden_4 = decode_hidden
                new_layer_past_kvs.append(past_kv)

            layer_past_kvs = new_layer_past_kvs
            if i == 0:
                decode_hidden_all_words[1] = decode_hidden_1
                decode_hidden_all_words[2] = decode_hidden_2
                decode_hidden_all_words[3] = decode_hidden_3
                decode_hidden_all_words[4] = decode_hidden_4
            else:
                decode_hidden_all_words[1] = torch.cat([decode_hidden_all_words[1],decode_hidden_1],dim=1)
                decode_hidden_all_words[2] = torch.cat([decode_hidden_all_words[2],decode_hidden_2],dim=1)
                decode_hidden_all_words[3] = torch.cat([decode_hidden_all_words[3],decode_hidden_3],dim=1)
                decode_hidden_all_words[4] = torch.cat([decode_hidden_all_words[4],decode_hidden_4],dim=1)

            pres = torch.argmax(decode_vocal_results,dim=2)
            results[:,i] = pres.squeeze(1)

            decode_inputs = torch.cat([decode_words,pres],dim=1)

        results = postprocess(decode_inputs)

        if return_vecs and return_scores:
            return results,vecs,scores
        elif return_vecs and not return_scores:
            return results,vecs
        elif not return_vecs and return_scores:
            return results,scores
        else:
            return results
        
if __name__ == '__main__':
    # 2 . 获得数据集来训练模型
    from datasets import load_dataset,DatasetDict
    from transformers import AutoTokenizer

    dataset = load_dataset("parquet",data_files=r"C:\Users\Administrator\Desktop\de2en\*.parquet")
    tokenizer = AutoTokenizer.from_pretrained(r"C:\Users\Administrator\Desktop\model_multilanguage")
    padding_idx = tokenizer.pad_token_id

    dataset = dataset['train'].train_test_split(test_size=0.1,seed=42)

    smaller_dataset = DatasetDict()
    for col_name in dataset:
        smaller_dataset[col_name] = dataset[col_name].select(range(int(len(dataset[col_name]) * 0.003     )))
    dataset = smaller_dataset

    def process(examples):
        inputs = [ex['de'] for ex in examples['translation']]
        targets = [ex['en'] for ex in examples['translation']]

        model_inputs = tokenizer(inputs,padding='max_length',truncation=True,max_length=200,return_tensors="pt")
        targets = tokenizer(inputs,padding='max_length',truncation=True,max_length=200,return_tensors="pt")

        model_inputs['labels'] = targets['input_ids']

        return model_inputs

    dataset = dataset.map(process,batched=True)
    dataset.remove_columns('translation')

    dataset = dataset.with_format("torch", columns=["input_ids", "attention_mask", "labels"])

    train_loader = DataLoader(dataset['train'],batch_size=16,shuffle=True)
    val_loader = DataLoader(dataset['test'],batch_size=16,shuffle=True)

    # 3. 训练transformer模型
    device = "cuda"

    model = Transformer().to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=5e-4,
        betas=(0.9,0.98),
        eps=1e-9
    )

    criterion = nn.CrossEntropyLoss(ignore_index=0)

    def get_lr_scheduler(optimizer,d_model=512,warmup_steps=4000):
        def lr_lambda(step):
            # a_step = step + 1
            # return (d_model**-0.5) * min(
            #     a_step**(-0.5),
            #     a_step * (warmup_steps ** (-1.5))
            # )
            return 1
        return LambdaLR(optimizer,lr_lambda)

    scheduler = get_lr_scheduler(optimizer)

    def train_epoch(model,dataloader,criterion,optimizer,scheduler,device):
        model.train()
        total_loss = 0.0
        for batch in tqdm.tqdm(dataloader,desc="训练"):
            encode_inputs = batch['input_ids'].to(device)
            decode_inputs = batch['labels'].to(device)

            logits,labels,aux_loss = model.train_forward(encode_inputs,decode_inputs)

            loss = criterion(logits.reshape(-1,logits.size(-1)),labels.reshape(-1))

            print(f'训练损失:{loss:.4f}')
            print(f'辅助损失:{aux_loss:.4f}')
            loss = loss + 0.1 * aux_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()

        return total_loss/len(dataloader)

    def validate(model,dataloader,criterion,device):
        model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for batch in tqdm.tqdm(dataloader,desc="验证"):
                print(batch)
                encode_inputs = batch['input_ids'].to(device)
                decode_inputs = batch['labels'].to(device)

                logits,labels,aux_loss = model.train_forward(encode_inputs,decode_inputs)
                loss = criterion(logits.reshape(-1,logits.size(-1)),labels.reshape(-1))

                print(f'验证损失:{loss:.4f}')
                print(f'辅助损失:{aux_loss:.4f}')
                total_loss += loss.item()

        return total_loss/len(dataloader)

    epochs = 3
    best_val_loss = float('inf')

    for epoch in range(epochs):
        print(f"\nEpoch{epoch+1}/{epochs}")

        train_loss = train_epoch(model,train_loader,criterion,optimizer,scheduler,device)

        val_loss = validate(model,val_loader,criterion,device)

        print(f"训练损失：{train_loss:.4f}，验证损失：{val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(),"transformer_model.pth")
            print(f"保存最佳模型(损失为{best_val_loss:.4f})")

    print("训练完成!")