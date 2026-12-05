"""ASTRA Native decoder-only Transformer and versioned tokenizer/checkpoint loading."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from typing import Any
try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None
PAD_ID, BOS_ID, EOS_ID = 256, 257, 258
BYTE_VOCAB_SIZE = 259
CHECKPOINT_FORMAT_VERSION = 2
class NativeModelUnavailable(RuntimeError): pass
class ByteTokenizer:
    vocab_size=BYTE_VOCAB_SIZE
    def encode(self,text,add_special_tokens=True):
        values=list(text.encode("utf-8")); return ([BOS_ID]+values+[EOS_ID]) if add_special_tokens else values
    def decode(self,tokens):
        return bytes(t for t in tokens if 0<=t<=255).decode("utf-8",errors="replace")
class SentencePieceTokenizer:
    def __init__(self,model_path):
        try: import sentencepiece as spm
        except ImportError as exc: raise NativeModelUnavailable("Install sentencepiece to load this ASTRA tokenizer.") from exc
        self.processor=spm.SentencePieceProcessor(model_file=str(model_path)); self.vocab_size=self.processor.get_piece_size()
        if (self.processor.pad_id(),self.processor.bos_id(),self.processor.eos_id())!=(PAD_ID,BOS_ID,EOS_ID):
            raise NativeModelUnavailable("Tokenizer special-token IDs do not match ASTRA.")
    def encode(self,text,add_special_tokens=True):
        values=self.processor.encode(text,out_type=int); return ([BOS_ID]+values+[EOS_ID]) if add_special_tokens else values
    def decode(self,tokens):
        return self.processor.decode([t for t in tokens if t not in (PAD_ID,BOS_ID,EOS_ID)])
def _sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1048576),b""): h.update(chunk)
    return h.hexdigest()
if torch is not None:
    class ASTRAConfig:
        def __init__(self,vocab_size=BYTE_VOCAB_SIZE,d_model=256,n_heads=4,n_layers=4,max_seq_len=512,dropout=0.1):
            if vocab_size<BYTE_VOCAB_SIZE: raise ValueError("vocab_size must include ASTRA special tokens")
            if n_heads<1 or d_model<32 or d_model%n_heads: raise ValueError("d_model must be >=32 and divisible by positive n_heads")
            if n_layers<1 or max_seq_len<32: raise ValueError("n_layers must be positive and max_seq_len >=32")
            if not 0<=dropout<1: raise ValueError("dropout must be in [0, 1)")
            self.vocab_size,self.d_model=vocab_size,d_model; self.n_heads,self.n_layers=n_heads,n_layers
            self.max_seq_len,self.dropout=max_seq_len,dropout
        def to_dict(self):
            return dict(vocab_size=self.vocab_size,d_model=self.d_model,n_heads=self.n_heads,n_layers=self.n_layers,max_seq_len=self.max_seq_len,dropout=self.dropout)
    class ASTRAForCausalLM(nn.Module):
        def __init__(self,config):
            super().__init__(); self.config=config
            self.token_embedding=nn.Embedding(config.vocab_size,config.d_model); self.position_embedding=nn.Embedding(config.max_seq_len,config.d_model)
            layer=nn.TransformerEncoderLayer(d_model=config.d_model,nhead=config.n_heads,dim_feedforward=config.d_model*4,dropout=config.dropout,batch_first=True,norm_first=True,activation="gelu")
            self.blocks=nn.TransformerEncoder(layer,num_layers=config.n_layers); self.final_norm=nn.LayerNorm(config.d_model)
            self.lm_head=nn.Linear(config.d_model,config.vocab_size,bias=False); self.lm_head.weight=self.token_embedding.weight
        def forward(self,input_ids,labels=None):
            _,length=input_ids.shape
            if length>self.config.max_seq_len: raise ValueError("Input exceeds configured context length")
            pos=torch.arange(length,device=input_ids.device).unsqueeze(0); hidden=self.token_embedding(input_ids)+self.position_embedding(pos)
            mask=torch.triu(torch.ones(length,length,device=input_ids.device,dtype=torch.bool),diagonal=1)
            logits=self.lm_head(self.final_norm(self.blocks(hidden,mask=mask))); loss=None
            if labels is not None:
                loss=nn.functional.cross_entropy(logits[:,:-1,:].contiguous().view(-1,self.config.vocab_size),labels[:,1:].contiguous().view(-1),ignore_index=-100)
            return {"logits":logits,"loss":loss}
        @torch.inference_mode()
        def generate(self,input_ids,max_new_tokens=128,temperature=0.8,top_k=40,top_p=0.92,repetition_penalty=1.08):
            if max_new_tokens<1 or temperature<0 or top_k<0 or not 0<top_p<=1 or repetition_penalty<1: raise ValueError("Invalid generation parameters")
            self.eval()
            for _ in range(max_new_tokens):
                logits=self(input_ids[:,-self.config.max_seq_len:])["logits"][:,-1,:]; logits[:,PAD_ID]=float("-inf"); logits[:,BOS_ID]=float("-inf")
                if repetition_penalty>1:
                    for tid in torch.unique(input_ids):
                        token=int(tid.item())
                        if token<logits.size(-1) and token not in (PAD_ID,BOS_ID,EOS_ID):
                            value=logits[:,token]; logits[:,token]=torch.where(value>0,value/repetition_penalty,value*repetition_penalty)
                if temperature==0: nxt=torch.argmax(logits,dim=-1,keepdim=True)
                else:
                    logits=logits/max(temperature,1e-5)
                    if top_k:
                        cutoff=torch.topk(logits,min(top_k,logits.size(-1))).values[:,-1:]; logits=logits.masked_fill(logits<cutoff,float("-inf"))
                    if top_p<1:
                        sorted_logits,indices=torch.sort(logits,descending=True); probs=torch.softmax(sorted_logits,dim=-1)
                        sorted_logits[probs.cumsum(dim=-1)-probs>=top_p]=float("-inf")
                        logits=torch.full_like(logits,float("-inf")).scatter(1,indices,sorted_logits)
                    nxt=torch.multinomial(torch.softmax(logits,dim=-1),1)
                input_ids=torch.cat((input_ids,nxt),dim=1)
                if torch.all(nxt==EOS_ID): break
            return input_ids
else:
    ASTRAConfig=ASTRAForCausalLM=None
def load_native_model(model_dir,device="cpu"):
    if torch is None: raise NativeModelUnavailable("ASTRA Native requires optional PyTorch.")
    directory=Path(model_dir); config_path=directory/"config.json"; weights=directory/"model.pt"; manifest_path=directory/"checkpoint_manifest.json"
    if not config_path.is_file() or not weights.is_file(): raise NativeModelUnavailable("ASTRA Native has no trained checkpoint yet.")
    if manifest_path.is_file():
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format_version")!=CHECKPOINT_FORMAT_VERSION: raise NativeModelUnavailable("Unsupported checkpoint format version.")
        if manifest.get("weights_sha256")!=_sha256(weights): raise NativeModelUnavailable("Checkpoint weights failed SHA-256 verification.")
        tok=manifest.get("tokenizer",{}); kind=tok.get("type")
        if kind=="sentencepiece":
            path=directory/tok.get("file","tokenizer.model")
            if not path.is_file() or tok.get("sha256")!=_sha256(path): raise NativeModelUnavailable("Tokenizer missing or SHA-256 verification failed.")
            tokenizer=SentencePieceTokenizer(path)
        elif kind=="byte": tokenizer=ByteTokenizer()
        else: raise NativeModelUnavailable("Unknown checkpoint tokenizer.")
    else: tokenizer=ByteTokenizer() # legacy v1 checkpoint compatibility
    config=ASTRAConfig(**json.loads(config_path.read_text(encoding="utf-8")))
    if config.vocab_size!=tokenizer.vocab_size: raise NativeModelUnavailable("Tokenizer vocabulary does not match model configuration.")
    model=ASTRAForCausalLM(config); model.load_state_dict(torch.load(weights,map_location=device,weights_only=True)); model.to(device).eval()
    return model,tokenizer
def generate_local(prompt,model_dir,max_new_tokens=256):
    model,tokenizer=load_native_model(model_dir); ids=torch.tensor([tokenizer.encode(prompt)],dtype=torch.long)
    if ids.shape[1]>model.config.max_seq_len: ids=ids[:,-model.config.max_seq_len:]
    output=model.generate(ids,max_new_tokens=max_new_tokens)
    return tokenizer.decode(output[0,ids.shape[1]:].tolist()).strip()
