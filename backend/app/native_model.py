"""ASTRA Native: RoPE + RMSNorm + SwiGLU decoder with KV-cache inference."""
from __future__ import annotations
import hashlib, json, math
from functools import lru_cache
from pathlib import Path
try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError:
    torch = nn = F = None

PAD_ID, BOS_ID, EOS_ID = 256, 257, 258
BYTE_VOCAB_SIZE = 259
CHECKPOINT_FORMAT_VERSION = 4

class NativeModelUnavailable(RuntimeError): pass

class ByteTokenizer:
    vocab_size=BYTE_VOCAB_SIZE
    def encode(self,text,add_special_tokens=True):
        values=list(text.encode("utf-8"))
        return ([BOS_ID]+values+[EOS_ID]) if add_special_tokens else values
    def decode(self,tokens):
        return bytes(t for t in tokens if 0<=t<=255).decode("utf-8",errors="replace")

class ASTRABPETokenizer:
    """ASTRA-owned byte-fallback BPE tokenizer; IDs 0..255 always encode UTF-8 bytes."""
    def __init__(self, merges=None):
        self.merges = [tuple(map(int, pair)) for pair in (merges or [])]
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.vocab_size = BYTE_VOCAB_SIZE + len(self.merges)
        self._byte_cache = {index: bytes([index]) for index in range(256)}

    @classmethod
    def train(cls, texts, vocab_size=1024, min_pair_frequency=2):
        if min_pair_frequency < 1:
            raise ValueError("min_pair_frequency must be positive")
        if vocab_size < BYTE_VOCAB_SIZE:
            raise ValueError("BPE vocabulary size must be at least 259")
        sequences = [list(text.encode("utf-8")) for text in texts if text]
        merges = []
        while BYTE_VOCAB_SIZE + len(merges) < vocab_size:
            counts = {}
            for sequence in sequences:
                for pair in zip(sequence, sequence[1:]):
                    counts[pair] = counts.get(pair, 0) + 1
            if not counts:
                break
            best_pair, frequency = min(
                counts.items(), key=lambda item: (-item[1], item[0])
            )
            if frequency < min_pair_frequency:
                break
            new_id = BYTE_VOCAB_SIZE + len(merges)
            merged_sequences = []
            for sequence in sequences:
                result = []
                index = 0
                while index < len(sequence):
                    if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == best_pair:
                        result.append(new_id)
                        index += 2
                    else:
                        result.append(sequence[index])
                        index += 1
                merged_sequences.append(result)
            sequences = merged_sequences
            merges.append(best_pair)
        return cls(merges)

    def encode(self, text, add_special_tokens=True):
        values = list(text.encode("utf-8"))
        while len(values) > 1:
            best_rank = None
            best_pair = None
            for pair in zip(values, values[1:]):
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pair = rank, pair
            if best_pair is None:
                break
            merged_id = BYTE_VOCAB_SIZE + best_rank
            result = []
            index = 0
            while index < len(values):
                if index + 1 < len(values) and (values[index], values[index + 1]) == best_pair:
                    result.append(merged_id)
                    index += 2
                else:
                    result.append(values[index])
                    index += 1
            values = result
        return ([BOS_ID] + values + [EOS_ID]) if add_special_tokens else values

    def _expand(self, token_id):
        if token_id in self._byte_cache:
            return self._byte_cache[token_id]
        merge_index = token_id - BYTE_VOCAB_SIZE
        if not 0 <= merge_index < len(self.merges):
            return b""
        left, right = self.merges[merge_index]
        value = self._expand(left) + self._expand(right)
        self._byte_cache[token_id] = value
        return value

    def decode(self, tokens):
        pieces = []
        for token in tokens:
            if token in (PAD_ID, BOS_ID, EOS_ID):
                continue
            if 0 <= token <= 255 or BYTE_VOCAB_SIZE <= token < self.vocab_size:
                pieces.append(self._expand(int(token)))
        return b"".join(pieces).decode("utf-8", errors="replace")

    def save(self, path):
        payload = {
            "format": "astra-bpe-v1",
            "base_vocab_size": BYTE_VOCAB_SIZE,
            "vocab_size": self.vocab_size,
            "special_tokens": {"pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID},
            "merges": [list(pair) for pair in self.merges],
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "astra-bpe-v1" or payload.get("base_vocab_size") != BYTE_VOCAB_SIZE:
            raise NativeModelUnavailable("Unsupported ASTRA BPE tokenizer format.")
        if payload.get("special_tokens") != {"pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID}:
            raise NativeModelUnavailable("ASTRA BPE special token IDs do not match.")
        merges = payload.get("merges")
        if not isinstance(merges, list):
            raise NativeModelUnavailable("ASTRA BPE merge table is invalid.")
        tokenizer = cls(merges)
        if payload.get("vocab_size") != tokenizer.vocab_size:
            raise NativeModelUnavailable("ASTRA BPE vocabulary size does not match its merge table.")
        if len(set(tokenizer.merges)) != len(tokenizer.merges):
            raise NativeModelUnavailable("ASTRA BPE merge table contains duplicate merges.")
        for rank, (left, right) in enumerate(tokenizer.merges):
            if not (0 <= left < BYTE_VOCAB_SIZE + rank and 0 <= right < BYTE_VOCAB_SIZE + rank):
                raise NativeModelUnavailable("ASTRA BPE merge table contains an invalid token reference.")
        return tokenizer


def _sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1048576),b""): digest.update(chunk)
    return digest.hexdigest()

if torch is not None:
    class ASTRAConfig:
        def __init__(self,vocab_size=BYTE_VOCAB_SIZE,d_model=256,n_heads=4,n_layers=4,max_seq_len=512,dropout=0.1,n_kv_heads=2):
            if vocab_size<BYTE_VOCAB_SIZE: raise ValueError("vocab_size must include ASTRA special tokens")
            if n_heads<1 or d_model<32 or d_model%n_heads: raise ValueError("d_model must be >=32 and divisible by positive n_heads")
            if n_layers<1 or max_seq_len<32: raise ValueError("n_layers must be positive and max_seq_len >=32")
            if not 0<=dropout<1: raise ValueError("dropout must be in [0, 1)")
            if (d_model//n_heads)%2: raise ValueError("head dimension must be even for rotary embeddings")
            if n_kv_heads < 1 or n_heads % n_kv_heads: raise ValueError("n_kv_heads must be positive and divide n_heads")
            self.vocab_size,self.d_model=vocab_size,d_model
            self.n_heads,self.n_layers=n_heads,n_layers; self.n_kv_heads=n_kv_heads
            self.max_seq_len,self.dropout=max_seq_len,dropout
        def to_dict(self):
            return dict(vocab_size=self.vocab_size,d_model=self.d_model,n_heads=self.n_heads,n_layers=self.n_layers,max_seq_len=self.max_seq_len,dropout=self.dropout,n_kv_heads=self.n_kv_heads)

    class RMSNorm(nn.Module):
        def __init__(self,dim,eps=1e-6):
            super().__init__(); self.weight=nn.Parameter(torch.ones(dim)); self.eps=eps
        def forward(self,x):
            variance=x.float().pow(2).mean(dim=-1,keepdim=True)
            return (x*torch.rsqrt(variance+self.eps).to(dtype=x.dtype))*self.weight

    def _rotate_half(x):
        first,second=x.chunk(2,dim=-1)
        return torch.cat((-second,first),dim=-1)

    def _apply_rope(x,positions):
        dim=x.size(-1)
        inv_freq=1.0/(10000**(torch.arange(0,dim,2,device=x.device,dtype=torch.float32)/dim))
        angles=positions.to(torch.float32).unsqueeze(-1)*inv_freq
        angles=torch.cat((angles,angles),dim=-1).unsqueeze(0).unsqueeze(0)
        cos=angles.cos().to(dtype=x.dtype); sin=angles.sin().to(dtype=x.dtype)
        return x*cos+_rotate_half(x)*sin

    class SwiGLU(nn.Module):
        def __init__(self,d_model):
            super().__init__()
            hidden=int((8*d_model/3+63)//64*64)
            self.gate=nn.Linear(d_model,hidden,bias=False)
            self.value=nn.Linear(d_model,hidden,bias=False)
            self.down=nn.Linear(hidden,d_model,bias=False)
        def forward(self,x):
            return self.down(F.silu(self.gate(x))*self.value(x))

    def _quantize_cache_tensor(x):
        scale=x.float().abs().amax(dim=-1,keepdim=True).clamp_min(1e-8)/127.0
        quantized=torch.round(x.float()/scale).clamp(-127,127).to(torch.int8)
        return quantized,scale

    def _dequantize_cache_tensor(quantized,scale,dtype):
        return (quantized.float()*scale).to(dtype=dtype)

    class CausalSelfAttention(nn.Module):
        def __init__(self,config):
            super().__init__(); self.heads=config.n_heads; self.kv_heads=config.n_kv_heads; self.groups=self.heads//self.kv_heads; self.head_dim=config.d_model//config.n_heads
            self.q_proj=nn.Linear(config.d_model,config.d_model,bias=False)
            self.k_proj=nn.Linear(config.d_model,self.kv_heads*self.head_dim,bias=False)
            self.v_proj=nn.Linear(config.d_model,self.kv_heads*self.head_dim,bias=False)
            self.out_proj=nn.Linear(config.d_model,config.d_model,bias=False)
            self.dropout=config.dropout
        def forward(self,x,past_key_value=None,use_cache=False,quantize_kv_cache=False):
            batch,q_len,_=x.shape
            q=self.q_proj(x).view(batch,q_len,self.heads,self.head_dim).transpose(1,2)
            k=self.k_proj(x).view(batch,q_len,self.kv_heads,self.head_dim).transpose(1,2)
            v=self.v_proj(x).view(batch,q_len,self.kv_heads,self.head_dim).transpose(1,2)
            past_len=0 if past_key_value is None else past_key_value[0].size(-2)
            positions=torch.arange(past_len,past_len+q_len,device=x.device)
            q=_apply_rope(q,positions); k=_apply_rope(k,positions)
            if past_key_value is not None and len(past_key_value)==4:
                past_k_q,past_v_q,past_k_scale,past_v_scale=past_key_value
                past_k=_dequantize_cache_tensor(past_k_q,past_k_scale,k.dtype)
                past_v=_dequantize_cache_tensor(past_v_q,past_v_scale,v.dtype)
                k=torch.cat((past_k,k),dim=-2)
                v=torch.cat((past_v,v),dim=-2)
                if use_cache and quantize_kv_cache:
                    new_k_q,new_k_scale=_quantize_cache_tensor(k[:,:,-q_len:,:])
                    new_v_q,new_v_scale=_quantize_cache_tensor(v[:,:,-q_len:,:])
                    present=(torch.cat((past_k_q,new_k_q),dim=-2),
                             torch.cat((past_v_q,new_v_q),dim=-2),
                             torch.cat((past_k_scale,new_k_scale),dim=-2),
                             torch.cat((past_v_scale,new_v_scale),dim=-2))
                else:
                    present=(k,v) if use_cache else None
            else:
                if past_key_value is not None:
                    k=torch.cat((past_key_value[0],k),dim=-2)
                    v=torch.cat((past_key_value[1],v),dim=-2)
                if use_cache and quantize_kv_cache:
                    k_q,k_scale=_quantize_cache_tensor(k[:,:,-q_len:,:])
                    v_q,v_scale=_quantize_cache_tensor(v[:,:,-q_len:,:])
                    if past_key_value is not None:
                        raise ValueError("Cannot switch KV-cache precision during generation")
                    present=(k_q,v_q,k_scale,v_scale)
                else:
                    present=(k,v) if use_cache else None
            key_len=k.size(-2)
            # Keep cache compact; expand KV heads only for the attention calculation.
            k_attn=k.repeat_interleave(self.groups,dim=1)
            v_attn=v.repeat_interleave(self.groups,dim=1)
            query_positions=torch.arange(past_len,past_len+q_len,device=x.device).unsqueeze(1)
            key_positions=torch.arange(key_len,device=x.device).unsqueeze(0)
            allowed=key_positions<=query_positions
            attention_mask=allowed.unsqueeze(0).unsqueeze(0)
            sdpa=getattr(F,"scaled_dot_product_attention",None)
            if sdpa is not None:
                # Explicit offset-aware mask is required for one-token cached decoding;
                # is_causal=True alone uses upper-left alignment for rectangular matrices.
                attended=sdpa(q,k_attn,v_attn,attn_mask=attention_mask,
                              dropout_p=self.dropout if self.training else 0.0,
                              is_causal=False)
            else:
                scores=torch.matmul(q,k_attn.transpose(-2,-1))/math.sqrt(self.head_dim)
                scores=scores.masked_fill(~attention_mask,float("-inf"))
                weights=torch.softmax(scores.float(),dim=-1).to(dtype=q.dtype)
                weights=F.dropout(weights,p=self.dropout,training=self.training)
                attended=torch.matmul(weights,v_attn)
            output=attended.transpose(1,2).contiguous().view(batch,q_len,-1)
            return self.out_proj(output),present

    class TransformerBlock(nn.Module):
        def __init__(self,config):
            super().__init__(); self.attn_norm=RMSNorm(config.d_model); self.ffn_norm=RMSNorm(config.d_model)
            self.attn=CausalSelfAttention(config); self.mlp=SwiGLU(config.d_model)
        def forward(self,x,past_key_value=None,use_cache=False,quantize_kv_cache=False):
            attended,present=self.attn(self.attn_norm(x),past_key_value,use_cache,quantize_kv_cache)
            x=x+attended; x=x+self.mlp(self.ffn_norm(x))
            return x,present

    class ASTRAForCausalLM(nn.Module):
        def __init__(self,config):
            super().__init__(); self.config=config
            self.token_embedding=nn.Embedding(config.vocab_size,config.d_model)
            self.blocks=nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
            self.final_norm=RMSNorm(config.d_model)
            self.lm_head=nn.Linear(config.d_model,config.vocab_size,bias=False)
            self.lm_head.weight=self.token_embedding.weight
            self.gradient_checkpointing = False
        def enable_gradient_checkpointing(self):
            self.gradient_checkpointing = True
        def disable_gradient_checkpointing(self):
            self.gradient_checkpointing = False
        def forward(self,input_ids,labels=None,past_key_values=None,use_cache=False,quantize_kv_cache=False):
            _,length=input_ids.shape
            past_length=0 if past_key_values is None else past_key_values[0][0].size(-2)
            if past_length+length>self.config.max_seq_len: raise ValueError("Input plus KV cache exceeds configured context length")
            hidden=self.token_embedding(input_ids); presents=[]
            for index,block in enumerate(self.blocks):
                past=None if past_key_values is None else past_key_values[index]
                if self.gradient_checkpointing and self.training and labels is not None and past_key_values is None and not use_cache:
                    from torch.utils.checkpoint import checkpoint
                    hidden=checkpoint(lambda states, layer=block: layer(states,None,False,False)[0], hidden, use_reentrant=False)
                    present=None
                else:
                    hidden,present=block(hidden,past,use_cache,quantize_kv_cache)
                if use_cache: presents.append(present)
            logits=self.lm_head(self.final_norm(hidden)); loss=None
            if labels is not None:
                if past_key_values is not None: raise ValueError("Labels are not supported with cached inference")
                targets=labels[:,1:].contiguous().view(-1)
                if not torch.any(targets!=-100):
                    raise ValueError("Training batch contains no supervised target tokens")
                loss=F.cross_entropy(logits[:,:-1,:].contiguous().view(-1,self.config.vocab_size),targets,ignore_index=-100)
            return {"logits":logits,"loss":loss,"past_key_values":tuple(presents) if use_cache else None}
        @torch.inference_mode()
        def generate(self,input_ids,max_new_tokens=128,temperature=0.8,top_k=40,top_p=0.92,repetition_penalty=1.08,quantize_kv_cache=False):
            if max_new_tokens<1 or temperature<0 or top_k<0 or not 0<top_p<=1 or repetition_penalty<1:
                raise ValueError("Invalid generation parameters")
            self.eval(); generated=input_ids; cache=None
            for _ in range(max_new_tokens):
                if cache is None or cache[0][0].size(-2)>=self.config.max_seq_len:
                    context=generated[:,-self.config.max_seq_len:]
                    result=self(context,use_cache=True,quantize_kv_cache=quantize_kv_cache); logits=result["logits"][:,-1,:]; cache=result["past_key_values"]
                else:
                    result=self(generated[:,-1:],past_key_values=cache,use_cache=True,quantize_kv_cache=quantize_kv_cache)
                    logits=result["logits"][:,-1,:]; cache=result["past_key_values"]
                logits[:,PAD_ID]=float("-inf"); logits[:,BOS_ID]=float("-inf")
                if repetition_penalty>1:
                    for tid in torch.unique(generated):
                        token=int(tid.item())
                        if token<logits.size(-1) and token not in (PAD_ID,BOS_ID,EOS_ID):
                            value=logits[:,token]; logits[:,token]=torch.where(value>0,value/repetition_penalty,value*repetition_penalty)
                if temperature==0: nxt=torch.argmax(logits,dim=-1,keepdim=True)
                else:
                    logits=logits/max(temperature,1e-5)
                    if top_k:
                        cutoff=torch.topk(logits,min(top_k,logits.size(-1))).values[:,-1:]
                        logits=logits.masked_fill(logits<cutoff,float("-inf"))
                    if top_p<1:
                        sorted_logits,indices=torch.sort(logits,descending=True); probs=torch.softmax(sorted_logits,dim=-1)
                        sorted_logits[probs.cumsum(dim=-1)-probs>=top_p]=float("-inf")
                        logits=torch.full_like(logits,float("-inf")).scatter(1,indices,sorted_logits)
                    nxt=torch.multinomial(torch.softmax(logits,dim=-1),1)
                generated=torch.cat((generated,nxt),dim=1)
                if torch.all(nxt==EOS_ID): break
            return generated
else:
    ASTRAConfig=ASTRAForCausalLM=RMSNorm=SwiGLU=None

def inspect_native_checkpoint(model_dir):
    """Validate checkpoint structure and integrity without loading model weights."""
    directory = Path(model_dir)
    required = {
        "config": directory / "config.json",
        "weights": directory / "model.pt",
        "manifest": directory / "checkpoint_manifest.json",
    }
    present = {name: path.is_file() for name, path in required.items()}
    if not any(present.values()):
        return {"ready": False, "status": "checkpoint_missing", "detail": "No ASTRA Native checkpoint files were found. Set ASTRA_NATIVE_MODEL_DIR to a directory containing config.json, model.pt and checkpoint_manifest.json from a successfully trained checkpoint."}
    if not all(present.values()):
        missing = [name for name, exists in present.items() if not exists]
        return {"ready": False, "status": "checkpoint_incomplete", "detail": "Missing checkpoint files: " + ", ".join(missing) + "."}
    try:
        config_data = json.loads(required["config"].read_text(encoding="utf-8"))
        manifest = json.loads(required["manifest"].read_text(encoding="utf-8"))
        if not isinstance(config_data, dict) or not isinstance(manifest, dict):
            raise ValueError("Checkpoint config and manifest must be JSON objects.")
        if manifest.get("format_version") != CHECKPOINT_FORMAT_VERSION:
            raise ValueError("Unsupported checkpoint format version.")
        if manifest.get("architecture") != config_data:
            raise ValueError("Checkpoint architecture manifest does not match config.")
        if required["weights"].stat().st_size == 0:
            raise ValueError("Checkpoint weights file is empty.")
        if manifest.get("weights_sha256") != _sha256(required["weights"]):
            raise ValueError("Checkpoint weights failed SHA-256 verification.")
        tokenizer = manifest.get("tokenizer")
        if not isinstance(tokenizer, dict):
            raise ValueError("Checkpoint tokenizer metadata is missing.")
        tokenizer_type = tokenizer.get("type")
        if tokenizer_type == "byte":
            vocab_size = BYTE_VOCAB_SIZE
        elif tokenizer_type == "astra_bpe":
            if tokenizer.get("file", "astra_bpe.json") != "astra_bpe.json":
                raise ValueError("Unexpected ASTRA BPE tokenizer artifact path.")
            tokenizer_path = directory / "astra_bpe.json"
            if not tokenizer_path.is_file() or tokenizer.get("sha256") != _sha256(tokenizer_path):
                raise ValueError("ASTRA BPE tokenizer missing or SHA-256 verification failed.")
            bpe_tokenizer = ASTRABPETokenizer.load(tokenizer_path)
            vocab_size = bpe_tokenizer.vocab_size
        else:
            raise ValueError("Unknown checkpoint tokenizer.")
        configured_vocab = int(config_data.get("vocab_size", -1))
        if vocab_size is not None and configured_vocab != vocab_size:
            raise ValueError("Tokenizer vocabulary does not match model configuration.")
        if tokenizer.get("vocab_size") != configured_vocab:
            raise ValueError("Tokenizer manifest vocabulary does not match model configuration.")
        if torch is None:
            return {"ready": False, "status": "runtime_dependency_missing", "detail": "Install the ASTRA local-model runtime dependency (PyTorch) to load this checkpoint."}
        validated_config = ASTRAConfig(**config_data)
        if validated_config.to_dict() != config_data:
            raise ValueError("Checkpoint architecture config is not canonical.")
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError, KeyError) as exc:
        return {"ready": False, "status": "checkpoint_invalid", "detail": str(exc)}
    return {"ready": True, "status": "checkpoint_present", "detail": "Checkpoint files and integrity metadata are valid."}


def load_native_model(model_dir,device="cpu"):
    directory=Path(model_dir); config_path=directory/"config.json"; weights=directory/"model.pt"; manifest_path=directory/"checkpoint_manifest.json"
    inspection = inspect_native_checkpoint(directory)
    if not inspection["ready"]:
        raise NativeModelUnavailable(inspection["detail"])
    if not manifest_path.is_file(): raise NativeModelUnavailable("Legacy checkpoint detected. Retrain with ASTRA checkpoint format 4; automatic architecture migration is not supported.")
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version")!=CHECKPOINT_FORMAT_VERSION: raise NativeModelUnavailable("Unsupported checkpoint format version; this architecture requires format 4.")
    if manifest.get("weights_sha256")!=_sha256(weights): raise NativeModelUnavailable("Checkpoint weights failed SHA-256 verification.")
    tok=manifest.get("tokenizer",{}); kind=tok.get("type")
    if kind=="astra_bpe":
        if tok.get("file","astra_bpe.json")!="astra_bpe.json": raise NativeModelUnavailable("Unexpected ASTRA BPE tokenizer artifact path.")
        path=directory/"astra_bpe.json"
        if not path.is_file() or tok.get("sha256")!=_sha256(path): raise NativeModelUnavailable("ASTRA BPE tokenizer missing or SHA-256 verification failed.")
        tokenizer=ASTRABPETokenizer.load(path)
    elif kind=="byte": tokenizer=ByteTokenizer()
    else: raise NativeModelUnavailable("Unknown checkpoint tokenizer.")
    config_data=json.loads(config_path.read_text(encoding="utf-8"))
    if manifest.get("architecture") != config_data:
        raise NativeModelUnavailable("Checkpoint architecture manifest does not match config.")
    config=ASTRAConfig(**config_data)
    if config.vocab_size!=tokenizer.vocab_size: raise NativeModelUnavailable("Tokenizer vocabulary does not match model configuration.")
    model=ASTRAForCausalLM(config); model.load_state_dict(torch.load(weights,map_location=device,weights_only=True)); model.to(device).eval()
    return model,tokenizer

def _checkpoint_file_signature(model_dir):
    """Return a cheap local-file identity used to invalidate the inference cache."""
    directory = Path(model_dir)
    names = ("config.json", "model.pt", "checkpoint_manifest.json", "astra_bpe.json")
    signature = []
    for name in names:
        path = directory / name
        try:
            stat = path.stat()
            signature.append((name, stat.st_mtime_ns, stat.st_size, getattr(stat, "st_ino", 0)))
        except OSError:
            signature.append((name, None, None, None))
    return tuple(signature)


@lru_cache(maxsize=2)
def _load_native_model_cached(model_dir, device, file_signature):
    # The regular loader still verifies manifest and SHA-256 on every cache miss.
    return load_native_model(model_dir, device=device)


def clear_native_model_cache():
    """Release cached model weights; useful after explicit model-management actions."""
    _load_native_model_cached.cache_clear()


def generate_local(prompt,model_dir,max_new_tokens=256):
    resolved_dir = str(Path(model_dir).expanduser().resolve())
    signature = _checkpoint_file_signature(resolved_dir)
    model,tokenizer=_load_native_model_cached(resolved_dir,"cpu",signature)
    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
    # Reserve one context position for BOS and retain the newest prompt tokens.
    max_prompt_tokens = max(0, model.config.max_seq_len - 1)
    if len(prompt_tokens) > max_prompt_tokens:
        prompt_tokens = prompt_tokens[-max_prompt_tokens:] if max_prompt_tokens else []
    ids = torch.tensor([[BOS_ID] + prompt_tokens], dtype=torch.long)
    output=model.generate(ids,max_new_tokens=max_new_tokens)
    return tokenizer.decode(output[0,ids.shape[1]:].tolist()).strip()
