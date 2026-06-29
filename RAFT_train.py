import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, prepare_model_for_kbit_training, TaskType
from trl import SFTTrainer

# ====================== НАСТРОЙКИ ======================
MODEL_NAME = "./Qwen2.5-7B-Instruct"
DATA_PATH = "Train.json"
OUTPUT_DIR = "./raft"

MAX_SEQ_LENGTH = 4096
BATCH_SIZE = 2
GRAD_ACCUM = 8
EPOCHS = 3
# ======================================================

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

print("Загрузка модели...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)
model = prepare_model_for_kbit_training(model)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

print("Загрузка токенизатора...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# Датасет
dataset = load_dataset("json", data_files={"train": DATA_PATH})["train"]
dataset = dataset.select(range(5000))

print(f"Примеров в датасете: {len(dataset)}")


def formatting_func(example):
    messages = [
        {"role": "system", "content": example["system_prompt"]},
        {"role": "user", "content": f"Documents:\n{example['documents']}\n\nQuestion: {example['question']}"},
        {"role": "assistant", "content": example["answer"]}
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False)


# LoRA
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["k_proj","o_proj","q_proj","v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=2e-4,
    num_train_epochs=EPOCHS,
    bf16=True,
    logging_steps=1,
    save_strategy="steps",
    save_steps=200,
    optim="paged_adamw_8bit",
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    report_to="none",
    max_grad_norm=0.3,
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=training_args,
    formatting_func=formatting_func,
    peft_config=lora_config,

)

print(" Начало обучения ")
trainer.train()

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Обучение завершено! Адаптер сохранён в: {OUTPUT_DIR}")
