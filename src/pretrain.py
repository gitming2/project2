import pandas as pd
from transformers import AutoTokenizer, DataCollatorForLanguageModeling
from transformers import TrainingArguments, Trainer , AutoModelForMaskedLM
from torch.utils.data import Dataset
import pytorch_lightning as pl
import torch
import wandb
from sklearn.model_selection import train_test_split


def load_data(file_path):
    """텍스트 파일을 읽어 DataFrame으로 반환합니다."""
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    return pd.DataFrame(lines, columns=['input'])


class LineByLineTextDataset(Dataset):
    def __init__(self, tokenizer, data_list, block_size):
        concated_ls = []
        # 두 개씩 문장 합치기
        # 데이터가 1개일 경우를 대비하여 루프 조건 수정
        if len(data_list) > 1:
            for i in range(1, len(data_list)):
                concated_ls.append(data_list[i-1] + " " + data_list[i])
        else:
            concated_ls = data_list

        batch_encoding = tokenizer(concated_ls, truncation=True, max_length=block_size, padding="max_length")
        self.examples = batch_encoding["input_ids"]
        self.examples = [{"input_ids": torch.tensor(e, dtype=torch.long)} for e in self.examples]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]
    

def set_trainer_for_pretraining(
        model,
        data_collator,
        train_dataset,
        eval_dataset,
        epoch = 5,
        batch_size = 8,
        accumalation_step = 1):
     # set training args
    training_args = TrainingArguments(
        report_to = 'wandb',
        output_dir='./mlm_output',
        overwrite_output_dir=True,
        num_train_epochs=epoch,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=accumalation_step,
        evaluation_strategy = 'steps',
        eval_steps=150,
        save_steps=150,
        save_total_limit=1,
        fp16=True,
        load_best_model_at_end=True,
        seed=42,
    )

    # set Trainer class for pre-training
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    return trainer


def pretrain():
    """MLM task 기반 사전학습 진행"""
    # fix a seed
    pl.seed_everything(seed=42, workers=False)

    # set device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # set model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained("klue/bert-base")
    model = AutoModelForMaskedLM.from_pretrained("klue/bert-base")
    model.to(device)
   
    df = load_data('/home/ghkfkd64a/project2/koco/combined.txt')
    all_lines = df['input'][:10000].tolist()

    train_input, eval_input = train_test_split(all_lines, test_size=0.1, random_state=42) # eval 10%

    train_dataset = LineByLineTextDataset(tokenizer, data_list=train_input, block_size=512)
    eval_dataset = LineByLineTextDataset(tokenizer, data_list=eval_input, block_size=512)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)

    trainer = set_trainer_for_pretraining(model, data_collator, train_dataset, eval_dataset)

    # train model
    print("--- Start train ---")
    trainer.train()
    print("--- Finish train ---")

    trainer.save_model("./pretrained")
    tokenizer.save_pretrained("./pretrained")
    
if __name__ == "__main__":
    wandb.init(project="project2", name="mlm_test")
    pretrain()