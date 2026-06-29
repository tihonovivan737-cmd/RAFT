import torch
import re
import json
import numpy as np
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from rouge_score import rouge_scorer
from bert_score import score as bert_score
from ragas import evaluate
from ragas.metrics import answer_similarity
from langchain_huggingface import HuggingFaceEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ====================== НАСТРОЙКИ ======================
BASE_MODEL = "./Qwen2.5-7B-Instruct"      # ← твоя локальная Qwen2.5
ADAPTER_PATH = "./raft"
TEST_PATH = "Test.json"
EVAL_SAMPLES = 100                      # сколько примеров оценивать
# ======================================================

def parse_contexts(docs_str: str):
    """Разбивает строку документов на отдельные Document:0, Document:1 и т.д."""
    if not docs_str or not docs_str.strip():
        return [""]

    # Разбиваем по Document:0, Document:1 и т.д.
    pattern = r'(Document:\d+[\s\S]*?)(?=Document:\d+|\Z)'
    matches = re.findall(pattern, docs_str, re.DOTALL)
    return [m.strip() for m in matches] if matches else [docs_str.strip()]


def extract_cited_docs(generated: str):

    tags = re.findall(r'<co:(\d+)>', generated, re.IGNORECASE)


    text_mentions = re.findall(
        r'(?:Document|Documents|doc|docs|document|documents)[:\s]*(\d+)',
        generated,
        re.IGNORECASE
    )

    # Объединяем оба источника и убираем дубликаты
    all_mentions = set(tags) | set(text_mentions)

    # Преобразуем в множество целых чисел
    return {int(x) for x in all_mentions if x.isdigit()}


def citation_accuracy(generated: str, cited_docs_str: str):

    if not cited_docs_str or cited_docs_str.strip() == "":
        return 1.0 if not extract_cited_docs(generated) else 0.0

    # Парсим требуемые документы из эталона
    cited_set = {int(x.strip()) for x in cited_docs_str.split(',') if x.strip().isdigit()}

    if not cited_set:
        return 1.0

    # Получаем все упомянутые документы (теги + текст)
    mentioned = extract_cited_docs(generated)

    if not mentioned:
        return 0.0

    # Считаем долю правильно упомянутых документов
    correct = len(mentioned & cited_set)
    return correct / len(cited_set)

# ==================== ЗАГРУЗКА ====================
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

def load_model(mode: str):  # mode = "base" или "lora"
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if mode == "lora":
        logger.info(f"Загружаем LoRA-адаптер из {ADAPTER_PATH}")
        model = PeftModel.from_pretrained(model, ADAPTER_PATH, is_trainable=False)
    model.eval()
    return model

def generate_answer(model, example):
    messages = [
        {"role": "system", "content": example["system_prompt"]},
        {"role": "user", "content": f"Documents:\n{example['documents']}\n\nQuestion: {example['question']}"}
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.1,
            do_sample=True,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated_ids = outputs[0][len(inputs.input_ids[0]):]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

# ==================== ОСНОВНАЯ ОЦЕНКА ====================
def run_evaluation(mode: int):
    mode_name = "BASE" if mode == 1 else "LoRA"
    model = load_model("base" if mode == 1 else "lora")

    # Embeddings для RAGAs
    embeddings = HuggingFaceEmbeddings(
        model_name="./all-MiniLM-L6-v2",
        model_kwargs={"device": "cuda"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
    )
    ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)

    # Загрузка теста
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    logger.info(f"Запуск {mode_name} на {min(EVAL_SAMPLES, len(data))} примерах...")

    questions = []
    generated_answers = []
    ground_truths = []
    contexts_list = []
    citation_scores = []

    for i, ex in enumerate(data[:EVAL_SAMPLES]):
        gen = generate_answer(model, ex)
        questions.append(ex["question"])
        generated_answers.append(gen)
        ground_truths.append(ex["answer"])
        contexts_list.append(parse_contexts(ex["documents"]))
        cit_score = citation_accuracy(gen, ex.get("cited_docs", ""))
        citation_scores.append(cit_score)
        print(f"Progress: {i+1}/{EVAL_SAMPLES} | Citation acc: {cit_score:.3f}")

    # Метрики
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_l = [scorer.score(gt, gen)["rougeL"].fmeasure for gen, gt in zip(generated_answers, ground_truths)]

    _, _, bert_f1 = bert_score(generated_answers, ground_truths, lang="en", device="cuda", batch_size=16)
    bert_f1 = bert_f1.tolist()

    # RAGAs
    ragas_dataset = Dataset.from_dict({
        "question": questions,
        "answer": generated_answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths,
    })
    ragas_result = evaluate(ragas_dataset, metrics=[answer_similarity], embeddings=ragas_embeddings)

    # Вывод
    print("\n" + "="*100)
    print(f"[{mode_name} MODEL] Qwen2.5")
    print(f"ROUGE-L          : {np.mean(rouge_l):.4f}")
    print(f"BERTScore F1     : {np.mean(bert_f1):.4f}")
    print(f"Answer Similarity: {np.mean(ragas_result['answer_similarity']):.4f}")
    print(f"Citation Accuracy: {np.mean(citation_scores):.4f}")
    print("="*100)

    # Сохранение
    df = pd.DataFrame({
        "citation_accuracy": citation_scores,
        "rouge_l": rouge_l,
        "bertscore_f1": bert_f1,
        "answer_similarity": ragas_result['answer_similarity'],
    })
    csv_name = f"results_{mode_name.lower()}.csv"
    df.to_csv(csv_name, index=False, encoding="utf-8")
    print(f"Результаты сохранены → {csv_name}")

if __name__ == "__main__":
    # Запуск BASE и LoRA по очереди

    run_evaluation(mode=2)
