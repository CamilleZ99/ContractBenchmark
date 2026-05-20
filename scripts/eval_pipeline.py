import os
import sys
import json
import yaml
import torch
import time
from typing import List, Dict, Optional, Any, Tuple
from tqdm import tqdm

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

_DEBUG_LOG_PATH = os.path.join(_PROJECT_ROOT, "debug-e45b03.log")
_DEBUG_SESSION_ID = "e45b03"
_DEBUG_LOG_PATH_CWD = os.path.join(os.getcwd(), "debug-e45b03.log")
_DEBUG_LOG_PATH_WSL = "/mnt/d/coding_project/contractbenchmark/debug-e45b03.log"


def _debug_log(run_id: str, hypothesis_id: str, location: str, message: str, data: Dict[str, Any]) -> None:
    payload = {
        "sessionId": _DEBUG_SESSION_ID,
        "runId": run_id,
        "hypothesisId": hypothesis_id,
        "location": location,
        "message": message,
        "data": data,
        "timestamp": int(time.time() * 1000),
    }
    line = json.dumps(payload, ensure_ascii=False) + "\n"
    wrote = False
    last_err = None
    for p in dict.fromkeys([_DEBUG_LOG_PATH, _DEBUG_LOG_PATH_CWD, _DEBUG_LOG_PATH_WSL]):
        try:
            with open(p, "a", encoding="utf-8") as f:
                f.write(line)
            wrote = True
        except Exception:
            last_err = f"{type(sys.exc_info()[1]).__name__}: {sys.exc_info()[1]}"
            continue
    if not wrote:
        print(
            f"[agent-log-write-failed] location={location} err={last_err}",
            file=sys.stderr,
            flush=True,
        )

from utils.clauseqa_retriever import ClauseQAQuestionRetriever
from utils.clauseqa_context_retriever_jina import ClauseQAContextRetrieverJina
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel, LoraConfig
from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU
from bert_score import score as bert_score_fn
# ======== Answer Cleaner ========
import re

# 仅在生成内容长度 >= min_cut_pos 之后才截断，避免误杀如 "The\nContext:..." 开头的短片段
STOP_MARKERS = [
    "\nSystem:", "\nUser:",
    "\nContext:",
    "System: <<SYS>>", "<<SYS>>", "<</SYS>>",
    "[/SYS]",
    "[/INST]",
    "\n###",
    "\nInstruction:",
    "\nResponse:",
]
TURN_MARKERS = [
    "<|im_start|>",
    "<|im_start|>user",
    "<|im_start|>system",
    "<|redacted_start_header_id|>",
]
DEFAULT_SYSTEM_PROMPT = "You are a legal assistant."
DEFAULT_RAG_SYSTEM_PROMPT = (
    "You are a legal document analyst. Use the provided context to answer the question accurately. "
    "If the context does not contain the answer, say that the information is insufficient."
)


def _resolve_corpus_path(path: str) -> str:
    p = (path or "").strip()
    if not p:
        return p
    if os.path.isabs(p):
        return os.path.normpath(p)
    return os.path.normpath(os.path.join(_PROJECT_ROOT, p))


def _eval_system_prompt(exp_cfg: Dict, exp_type: str) -> str:
    if exp_type == "rag":
        return (
            exp_cfg.get("rag_system_prompt")
            or exp_cfg.get("system_prompt")
            or DEFAULT_RAG_SYSTEM_PROMPT
        )
    if exp_cfg.get("adapter_path") and not exp_cfg.get("use_base_system_prompt"):
        return exp_cfg.get("system_prompt") or DEFAULT_RAG_SYSTEM_PROMPT
    return exp_cfg.get("system_prompt") or DEFAULT_SYSTEM_PROMPT


def _chat_template_supports_system_role(chat_template: Optional[str]) -> bool:
    """判断 tokenizer 的 chat 模板能否接受独立的 system 消息（Saul 等 legacy 模板不行）。"""
    if not chat_template or not str(chat_template).strip():
        return False
    ct = str(chat_template)
    if "Only user and assistant roles are supported" in ct:
        return False
    if (
        'messages[0]["role"] == "system"' in ct
        or "messages[0]['role'] == 'system'" in ct
        or "messages[0][\"role\"] == \"system\"" in ct
    ):
        return True
    # Llama 3/4：循环里用 message['role'] 拼头
    if "start_header_id" in ct and "eot_id" in ct and "message" in ct:
        return True
    # 部分模板用 loop_messages 但仍支持首条 system（如经微调的 jinja）
    if "{% if messages[0]" in ct and "system" in ct and "role" in ct:
        if "Only user and assistant" not in ct:
            return True
    return False


def _rag_context_text_for_prompt(
    item: Dict,
    exp_cfg: Dict,
    context_override: Optional[str],
) -> str:
    """RAG 下写入 User 消息中 Context: 后的纯文本（gold 或 retrieve，并已按 rag_context_max_chars 截断）。"""
    src = (exp_cfg.get("rag_context_source") or "gold").lower()
    if src == "retrieve":
        c = (context_override if context_override is not None else "") or ""
    else:
        c = (item.get("context") or "").strip()
    max_chars = exp_cfg.get("rag_context_max_chars")
    if max_chars is not None and max_chars > 0 and len(c) > max_chars:
        c = c[:max_chars] + "\n[... context truncated for eval ...]"
    return c


def _user_content_for_eval(
    item: Dict,
    exp_cfg: Dict,
    context_override: Optional[str],
) -> str:
    """与 train_instruct 中 user 段一致：Context + Question（无 context 时用空 Context 占位）。"""
    exp_type = (exp_cfg.get("type") or "base").lower()
    q = (item.get("question") or "").strip()
    if exp_type == "rag":
        c = _rag_context_text_for_prompt(item, exp_cfg, context_override)
        return f"Context: {c}\nQuestion: {q}"
    return f"Context: \nQuestion: {q}"


def build_eval_prompt(
    tokenizer,
    item: Dict,
    exp_cfg: Dict,
    context_override: Optional[str],
) -> str:
    """
    prompt_format:
      - chat（默认）: tokenizer.apply_chat_template，与 HF 官方 instruct 格式一致
      - legacy_plain: 旧版 System/User/Assistant 纯文本；非 rag 时 User 仅含问题
    chat_system_mode（仅 chat）:
      - auto: 自动判断是否支持独立 system（Saul 用 merged <<SYS>>）
      - split: 强制 system + user（Llama/Qwen/Mistral）
      - merged: 强制单条 user 内嵌 <<SYS>>（与 train_instruct 中 Mistral 分支一致）
    """
    exp_type = (exp_cfg.get("type") or "base").lower()
    system = _eval_system_prompt(exp_cfg, exp_type)
    fmt = (exp_cfg.get("prompt_format") or "chat").lower()

    if fmt == "legacy_plain":
        if exp_type == "rag":
            ub = _user_content_for_eval(item, exp_cfg, context_override)
            return f"System: {system}\nUser: {ub}\nAssistant:"
        return f"System: {system}\nUser: {(item.get('question') or '').strip()}\nAssistant:"

    user_content = _user_content_for_eval(item, exp_cfg, context_override)
    ct = getattr(tokenizer, "chat_template", None)
    if ct:
        # auto | split（独立 system）| merged（<<SYS>> 塞进单条 user，Saul 必需）
        mode = (exp_cfg.get("chat_system_mode") or "auto").lower()
        if mode == "merged":
            use_split = False
        elif mode == "split":
            use_split = True
        else:
            use_split = _chat_template_supports_system_role(ct)
        if use_split:
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ]
        else:
            # Saul 等 legacy Mistral / 或显式 merged：system 包进 [INST]，与 train_instruct 一致
            merged = f"<<SYS>>\n{system}\n<</SYS>>\n\n{user_content}"
            messages = [{"role": "user", "content": merged}]
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            if use_split and len(messages) > 1:
                merged = f"<<SYS>>\n{system}\n<</SYS>>\n\n{user_content}"
                messages = [{"role": "user", "content": merged}]
                return tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            raise

    return f"System: {system}\nUser: {user_content}\nAssistant:"


def clean_answer(text: str, min_cut_pos: int = 24) -> str:
    if not text:
        return ""
    t = text.strip()

    if "Assistant:" in t:
        t = t.split("Assistant:", 1)[-1].strip()

    markers = list(dict.fromkeys(STOP_MARKERS + TURN_MARKERS))
    cut = len(t)
    # 长标记优先，避免短串 <|im_start|> 误匹配长标记前缀（在 min_cut_pos 之后仍按首次出现截断）
    for m in sorted(markers, key=len, reverse=True):
        idx = t.find(m)
        if idx != -1 and idx >= min_cut_pos:
            cut = min(cut, idx)

    t = t[:cut].strip()
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t

class MetricCalculator:
    def __init__(self):
        print("✅ 正在使用本地指标计算器 (不依赖 evaluate 库)")
        # 初始化 ROUGE 评分器 (纯 Python)
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        # 初始化 BLEU 评分器 (sacrebleu)
        self.bleu_scorer = BLEU()

    def calculate(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        if not predictions or not references:
            return {}

        # 1. 计算 ROUGE (逐条计算取平均)
        all_rouge_scores = []
        for p, r in zip(predictions, references):
            all_rouge_scores.append(self.rouge_scorer.score(r, p))
        
        avg_rougeL = sum(s['rougeL'].fmeasure for s in all_rouge_scores) / len(all_rouge_scores)

        # 2. 计算 BLEU (sacrebleu 接受列表输入)
        bleu_res = self.bleu_scorer.corpus_score(predictions, [references])
        
        # 3. 计算 BERTScore (直接调用库函数)
        # 指定 model_type 避开 roberta-large 这种下载地狱
        P, R, F1 = bert_score_fn(
            predictions, 
            references, 
            lang="en", 
            model_type="distilbert-base-uncased", # 体积小，下载快
            device="cuda" if torch.cuda.is_available() else "cpu"
        )
        avg_bert_f1 = F1.mean().item()

        return {
            "rougeL": round(avg_rougeL, 4),
            "bleu": round(bleu_res.score / 100, 4), # sacrebleu 返回 0-100，我们转为 0-1
            "bertScore_f1": round(avg_bert_f1, 4)
        }
# ======== 模型加载与推理逻辑 ========
class ModelEvaluator:
    def __init__(self, exp_config: Dict, retriever: Optional[Any] = None):
        self.cfg = exp_config
        self.retriever = retriever
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load_resource(self):
        base_path = self.cfg["base_model_path"]
        adapter_path = self.cfg.get("adapter_path")
        if not os.path.isabs(base_path):
            base_path = os.path.normpath(os.path.join(_PROJECT_ROOT, base_path))
        if adapter_path and not os.path.isabs(adapter_path):
            adapter_path = os.path.normpath(os.path.join(_PROJECT_ROOT, adapter_path))

        print(f"📦 加载基座: {base_path}", flush=True)
        print("   (tokenizer …)", flush=True)
        use_fast = self.cfg.get("tokenizer_use_fast", True)
        if use_fast is None:
            use_fast = True
        use_fast = bool(use_fast)
        # region agent log
        try:
            import transformers  # type: ignore
            tf_ver = getattr(transformers, "__version__", "unknown")
        except Exception:
            tf_ver = "import_error"
        try:
            import tokenizers  # type: ignore
            tk_ver = getattr(tokenizers, "__version__", "unknown")
        except Exception:
            tk_ver = "import_error"
        _debug_log(
            run_id="pre-fix",
            hypothesis_id="H1_H2_H3",
            location="eval_pipeline.py:tokenizer_preload",
            message="Tokenizer load start",
            data={
                "exp_name": self.cfg.get("name"),
                "base_path": base_path,
                "use_fast_config": use_fast,
                "tokenizer_json_exists": os.path.isfile(os.path.join(base_path, "tokenizer.json")),
                "tokenizer_model_exists": os.path.isfile(os.path.join(base_path, "tokenizer.model")),
                "config_json_exists": os.path.isfile(os.path.join(base_path, "config.json")),
                "transformers_version": tf_ver,
                "tokenizers_version": tk_ver,
            },
        )
        # endregion
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                base_path, trust_remote_code=True, use_fast=use_fast
            )
            # region agent log
            _debug_log(
                run_id="pre-fix",
                hypothesis_id="H1_H4",
                location="eval_pipeline.py:tokenizer_fast_success",
                message="Tokenizer loaded without fallback",
                data={
                    "exp_name": self.cfg.get("name"),
                    "tokenizer_type": type(tokenizer).__name__,
                    "is_fast": bool(getattr(tokenizer, "is_fast", False)),
                },
            )
            # endregion
        except Exception as e:
            # region agent log
            _debug_log(
                run_id="pre-fix",
                hypothesis_id="H1_H2_H3",
                location="eval_pipeline.py:tokenizer_fast_exception",
                message="Tokenizer load failed on first attempt",
                data={
                    "exp_name": self.cfg.get("name"),
                    "use_fast_attempt": use_fast,
                    "error_type": type(e).__name__,
                    "error_text": str(e)[:500],
                },
            )
            # endregion
            if use_fast:
                print(
                    f"   ⚠️  Fast tokenizer 加载失败，回退 use_fast=False ({type(e).__name__})",
                    flush=True,
                )
                tokenizer = AutoTokenizer.from_pretrained(
                    base_path, trust_remote_code=True, use_fast=False
                )
                # region agent log
                _debug_log(
                    run_id="pre-fix",
                    hypothesis_id="H1_H2",
                    location="eval_pipeline.py:tokenizer_fallback_success",
                    message="Tokenizer loaded with fallback use_fast=False",
                    data={
                        "exp_name": self.cfg.get("name"),
                        "tokenizer_type": type(tokenizer).__name__,
                        "is_fast": bool(getattr(tokenizer, "is_fast", False)),
                    },
                )
                # endregion
            else:
                if "ModelWrapper" in str(e):
                    raise RuntimeError(
                        "Tokenizer 加载失败：当前环境在 use_fast=False 下仍走到了 fast tokenizer，且解析 tokenizer.json 失败（ModelWrapper）。"
                        "这通常是 transformers/tokenizers 版本或安装来源不一致导致（例如 editable 的自定义 transformers）。"
                        f" base_path={base_path}, transformers={tf_ver}, tokenizers={tk_ver}, tokenizer.model_exists={os.path.isfile(os.path.join(base_path, 'tokenizer.model'))}。"
                        "建议：在同一虚拟环境中重装官方配对版本（移除本地 editable transformers）后重试。"
                    ) from e
                raise
        tokenizer.pad_token = tokenizer.eos_token

        print("   (4bit 基座权重加载中，可能需数分钟 …)", flush=True)
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, 
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        
        model = AutoModelForCausalLM.from_pretrained(
            base_path, quantization_config=bnb_cfg, device_map="auto", trust_remote_code=True
        )

        if adapter_path:
            print(f"🎗️  挂载适配器: {adapter_path}")
            # 核心补丁：过滤非法参数
            with open(os.path.join(adapter_path, "adapter_config.json"), "r") as f:
                raw_cfg = json.load(f)
            valid_keys = LoraConfig().__dict__.keys()
            refined_cfg = {k: v for k, v in raw_cfg.items() if k in valid_keys or k == "peft_type"}
            for k in [
                "arrow_config",
                "corda_config",
                "eva_config",
                "qalora_group_size",
                "lora_bias",
            ]:
                refined_cfg.pop(k, None)
            
            model = PeftModel.from_pretrained(model, adapter_path, config=LoraConfig(**refined_cfg))
        
        return model.eval(), tokenizer

    def run(self, test_data: List[Dict]) -> Tuple[List[str], Optional[List[str]]]:
        print(
            f"   推理样本数: {len(test_data)}（进度条在下方）",
            flush=True,
        )
        model, tokenizer = self.load_resource()
        preds: List[str] = []
        is_rag = (self.cfg.get("type") or "").lower() == "rag"
        rag_contexts: Optional[List[str]] = [] if is_rag else None

        for item in tqdm(test_data, desc=f"推理中 [{self.cfg['name']}]"):
            ctx_override: Optional[str] = None
            if is_rag:
                if (self.cfg.get("rag_context_source") or "gold").lower() == "retrieve":
                    if self.retriever is None:
                        raise RuntimeError(
                            f"实验 [{self.cfg['name']}] 配置了 rag_context_source=retrieve 但未注入检索器"
                        )
                    ctx_override = self.retriever.get_context_for_prompt(
                        item.get("question", ""),
                        top_k=int(self.cfg.get("retrieval_top_k", 1)),
                        skip_exact_question=bool(
                            self.cfg.get("retrieval_skip_exact_question", False)
                        ),
                        separator=str(self.cfg.get("retrieval_context_separator", "\n\n---\n\n")),
                    )

            prompt = build_eval_prompt(tokenizer, item, self.cfg, ctx_override)
            model_device = next(model.parameters()).device
            inputs = tokenizer(prompt, return_tensors="pt")
            inputs = {k: v.to(model_device) for k, v in inputs.items()}
            input_len = inputs["input_ids"].shape[1]

            pad_id = tokenizer.pad_token_id
            if pad_id is None:
                pad_id = tokenizer.eos_token_id

            max_new = int(self.cfg.get("max_new_tokens", 512))
            rep_pen = float(self.cfg.get("repetition_penalty", 1.08))
            gen_kw = dict(
                max_new_tokens=max_new,
                do_sample=False,
                repetition_penalty=rep_pen,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            with torch.no_grad():
                outputs = model.generate(**inputs, **gen_kw)

            new_ids = outputs[0, input_len:]
            ans = tokenizer.decode(new_ids, skip_special_tokens=True)
            min_cut = int(self.cfg.get("clean_answer_min_cut_pos", 24))
            ans = clean_answer(ans, min_cut_pos=min_cut)
            preds.append(ans)
            if is_rag and rag_contexts is not None:
                rag_contexts.append(_rag_context_text_for_prompt(item, self.cfg, ctx_override))

        # 强制清理显存
        del model
        torch.cuda.empty_cache()
        return preds, rag_contexts

def _needs_retriever(exp: Dict) -> bool:
    return (
        (exp.get("type") or "").lower() == "rag"
        and (exp.get("rag_context_source") or "gold").lower() == "retrieve"
    )


def _build_retriever_from_config(config: Dict) -> Optional[Any]:
    """若任一实验需要检索，则构建一份共用索引（所有 retrieve 实验须指向同一语料与同一 retrieval_implementation）。"""
    exps: List[Dict[str, Any]] = config.get("experiments") or []
    if not any(_needs_retriever(e) for e in exps):
        return None

    defaults = config.get("retrieval_defaults") or {}
    fallback_corpus = defaults.get("corpus_path") or "data/processed/clauseqa_data_final.jsonl"

    resolved_paths: List[str] = []
    impls: List[str] = []
    backends: List[str] = []
    st_models: List[str] = []
    jina_models: List[str] = []
    encode_batches: List[int] = []
    passage_on_cpu: List[bool] = []
    passage_max_chars_list: List[int] = []
    query_on_cpu: List[bool] = []

    def _impl_for_exp(e: Dict[str, Any]) -> str:
        return (
            e.get("retrieval_implementation")
            or defaults.get("retrieval_implementation")
            or "question"
        ).strip().lower()

    for e in exps:
        if not _needs_retriever(e):
            continue
        p = e.get("retrieval_corpus_path") or fallback_corpus
        resolved_paths.append(_resolve_corpus_path(p))
        impls.append(_impl_for_exp(e))
        backends.append(
            (e.get("retrieval_backend") or defaults.get("backend") or "auto").strip().lower()
        )
        st_models.append(
            e.get("retrieval_sentence_transformer_model")
            or defaults.get("sentence_transformer_model")
            or "sentence-transformers/all-MiniLM-L6-v2"
        )
        jina_models.append(
            e.get("retrieval_jina_model")
            or defaults.get("retrieval_jina_model")
            or "jinaai/jina-embeddings-v2-base-en"
        )
        eb = e.get("retrieval_encode_batch_size")
        if eb is None:
            eb = defaults.get("retrieval_encode_batch_size")
        encode_batches.append(int(eb if eb is not None else 4))

        poc = e.get("retrieval_encode_passages_on_cpu")
        if poc is None:
            poc = defaults.get("retrieval_encode_passages_on_cpu")
        if poc is None:
            poc = True
        passage_on_cpu.append(bool(poc))

        pmc = e.get("retrieval_passage_max_chars")
        if pmc is None:
            pmc = defaults.get("retrieval_passage_max_chars")
        if pmc is None:
            pmc = 12288
        passage_max_chars_list.append(int(pmc))

        qoc = e.get("retrieval_encode_query_on_cpu")
        if qoc is None:
            qoc = defaults.get("retrieval_encode_query_on_cpu")
        if qoc is None:
            qoc = False
        query_on_cpu.append(bool(qoc))

    unique_paths = list(dict.fromkeys(resolved_paths))
    if len(unique_paths) > 1:
        raise ValueError(
            "多个实验的 retrieval_corpus_path 解析后不一致，当前仅支持共享同一检索语料。"
        )

    resolved = unique_paths[0]
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"检索语料不存在: {resolved}")

    unique_impls = list(dict.fromkeys(impls))
    if len(unique_impls) > 1:
        raise ValueError(
            "多个实验的 retrieval_implementation 不一致，当前仅支持共享同一检索实现："
            + ", ".join(unique_impls)
        )
    impl = unique_impls[0]

    if impl in ("context_jina", "jina_context", "clauseqa_context_jina"):
        ujm = list(dict.fromkeys(jina_models))
        if len(ujm) > 1:
            raise ValueError(
                "多个实验的 retrieval_jina_model 不一致：" + ", ".join(ujm)
            )
        ueb = list(dict.fromkeys(encode_batches))
        if len(ueb) > 1:
            raise ValueError(
                "多个实验的 retrieval_encode_batch_size 不一致：" + repr(ueb)
            )
        upoc = list(dict.fromkeys(passage_on_cpu))
        if len(upoc) > 1:
            raise ValueError(
                "多个实验的 retrieval_encode_passages_on_cpu 不一致：" + repr(upoc)
            )
        upmc = list(dict.fromkeys(passage_max_chars_list))
        if len(upmc) > 1:
            raise ValueError(
                "多个实验的 retrieval_passage_max_chars 不一致：" + repr(upmc)
            )
        uqoc = list(dict.fromkeys(query_on_cpu))
        if len(uqoc) > 1:
            raise ValueError(
                "多个实验的 retrieval_encode_query_on_cpu 不一致：" + repr(uqoc)
            )
        return ClauseQAContextRetrieverJina(
            resolved,
            model_id=ujm[0],
            encode_batch_size=ueb[0],
            encode_passages_on_cpu=upoc[0],
            passage_max_chars=upmc[0],
            encode_query_on_cpu=uqoc[0],
        )

    ub = list(dict.fromkeys(backends))
    if len(ub) > 1:
        raise ValueError("多个实验的 retrieval_backend 不一致：" + ", ".join(ub))
    ust = list(dict.fromkeys(st_models))
    if len(ust) > 1:
        raise ValueError(
            "多个实验的 retrieval_sentence_transformer_model 不一致：" + ", ".join(ust)
        )

    if impl in ("question", "clauseqa_question", ""):
        return ClauseQAQuestionRetriever(
            resolved,
            backend=ub[0] or "auto",
            sentence_transformer_model=ust[0],
        )
    raise ValueError(
        f"未知 retrieval_implementation: {impl!r}（支持 question | context_jina）"
    )


# ======== 主流水线 ========
def main_pipeline(config_path: str):
    cfg_abs = (
        config_path
        if os.path.isabs(config_path)
        else os.path.normpath(os.path.join(_PROJECT_ROOT, config_path))
    )
    print("=" * 60, flush=True)
    print("ContractBenchmark eval_pipeline 启动", flush=True)
    print(f"  配置: {cfg_abs}", flush=True)
    print(f"  CWD:  {os.getcwd()}", flush=True)
    print(f"  项目根: {_PROJECT_ROOT}", flush=True)

    with open(cfg_abs, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    out_dir = config["output_dir"]
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(_PROJECT_ROOT, out_dir)
    config["output_dir"] = os.path.normpath(out_dir)

    os.makedirs(config["output_dir"], exist_ok=True)

    test_path = config["data"]["test_path"]
    if not os.path.isabs(test_path):
        test_path = os.path.join(_PROJECT_ROOT, test_path)
    print(f"  测试集: {test_path}", flush=True)
    with open(test_path, "r", encoding="utf-8") as f:
        test_data = [json.loads(line) for line in f if line.strip()]
    references = [item["answer"] for item in test_data]
    print(f"  测试条数: {len(test_data)}", flush=True)

    exps = config.get("experiments") or []
    print(f"  计划实验数: {len(exps)}", flush=True)
    for e in exps:
        out_f = os.path.join(config["output_dir"], f"{e['name']}_results.json")
        st = "将运行" if not os.path.exists(out_f) else "跳过(已有结果)"
        print(f"    - {e['name']}: {st}", flush=True)
    print("=" * 60, flush=True)

    calculator = MetricCalculator()

    shared_retriever = _build_retriever_from_config(config)

    for exp in config["experiments"]:
        output_file = os.path.join(config["output_dir"], f"{exp['name']}_results.json")

        # 如果已经跑过了且在配置中没要求重跑，则跳过（可选）
        if os.path.exists(output_file):
            print(f"⏩ 跳过已存在的实验: {exp['name']}", flush=True)
            continue

        if _needs_retriever(exp) and shared_retriever is None:
            raise RuntimeError(f"实验 [{exp['name']}] 需要检索器但构建失败")

        print(f"\n▶ 开始实验: {exp['name']} | type={exp.get('type', 'base')}", flush=True)
        evaluator = ModelEvaluator(exp, retriever=shared_retriever)
        predictions, rag_contexts_list = evaluator.run(test_data)

        # 计算指标
        metrics = calculator.calculate(predictions, references)

        rag_src = None
        if (exp.get("type") or "").lower() == "rag":
            rag_src = (exp.get("rag_context_source") or "gold").lower()

        # 独立保存结果（解码策略与全模型一致，便于复现）
        result_bundle = {
            "experiment_name": exp["name"],
            "eval_mode": exp.get("type") or "base",
            "rag_context_source": rag_src,
            "uses_gold_context": rag_src == "gold",
            "uses_retrieved_context": rag_src == "retrieve",
            "decode": {
                "uses_chat_template_when_available": True,
                "assistant_new_tokens_only": True,
                "prompt_format": exp.get("prompt_format") or "chat",
                "chat_system_mode": exp.get("chat_system_mode") or "auto",
                "clean_answer_min_cut_pos": int(exp.get("clean_answer_min_cut_pos", 24)),
                "max_new_tokens": int(exp.get("max_new_tokens", 512)),
            },
            "metrics": metrics,
            "predictions": predictions,
            "references": references,
        }
        if rag_contexts_list is not None:
            result_bundle["rag_contexts"] = rag_contexts_list
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(result_bundle, f, ensure_ascii=False, indent=4)
        print(f"✅ 结果已存至: {output_file}", flush=True)

if __name__ == "__main__":
    import argparse

    _ap = argparse.ArgumentParser()
    _ap.add_argument(
        "--config",
        default=os.path.join(_PROJECT_ROOT, "configs", "evals", "eval_vanilla_base_eval_dataset.yaml"),
        help="评测 YAML，例如 configs/evals/eval_rag_base_eval_dataset.yaml",
    )
    _args = _ap.parse_args()
    _cfg = (
        _args.config
        if os.path.isabs(_args.config)
        else os.path.join(_PROJECT_ROOT, _args.config)
    )
    main_pipeline(_cfg)