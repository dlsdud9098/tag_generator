import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import BertModel, DistilBertModel
import pandas as pd
from kobert import get_tokenizer, get_vocab
import gluonnlp as nlp
from transformers import get_linear_schedule_with_warmup
import re
import ast

TRAIN_DATA_PATH = 'datas/train_data.csv'
OUTPUT_DIR = 'outputs'

class KoBERTMultiClassfier(nn.Module):
    def __init__(self,model_name, num_labels, dropout_rate=0.1):
        super().__init__()
        # self.kobert = AutoModel.from_pretrained("monologg/kobert")
        self.kobert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(768, num_labels)

    
    def forward(self, input_ids, attention_mask, token_type_ids):
        # kobert로 텍스트 인코딩
        outputs = self.kobert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        # CLS 토큰의 표현 추출
        pooled_output = outputs.pooler_output

        # 드롭아웃 적용
        pooled_output = self.dropout(pooled_output)

        # 분류 레이아웃 적용
        logits = self.classifier(pooled_output)

        # sigmod 활성화
        return torch.sigmoid(logits)
    
    def __init_weight__(self):
        # 분류 헤드의 가중치를 초기화
        # Xavier 초기화를 사용하여 가중치를 초기화하고,
        # 바이어스는 0으로 초기화합니다.
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

def adult_to_int(data):
    if data == True or data == "True":
        return '전체이용가'
    else:
        return '19세이용가'

def process_data_csv(csv_path, max_len):
    df = pd.read_csv(csv_path, encoding='utf-8', low_memory=False)
    df = df[['title', 'author', 'summary', 'genre', 'adult', 'tags']]

    df['adult'] = df['adult'].map(adult_to_int)


    # KoBERT 토크나이저 획득
    tokenizer = get_tokenizer()
    vocab = get_vocab()          # KoBERT 어휘사전
    tok = nlp.data.BERTSPTokenizer(tokenizer, vocab, lower=False)

    def tokenize_text(text):
        tokens = tok(text)
        if len(tokens) > max_len - 2:
            tokens = tokens[:max_len-2]
        return ['[CLS]'] + tokens + ['[SEP]']
    
    df['combined_text'] = df['title'] + ' ' +\
                 df['author'] + ' ' +\
                 df['summary'] + ' ' +\
                 df['genre'] + ' ' +\
                 df['adult']

    df['tokenized'] = df['combined_text'].apply(tokenize_text)

    return df

# 태그 목록 생성
def safe_literal_eval(val):
    if isinstance(val, str):
        try:
            return [i.replace(',', '') for i in ast.literal_eval(val)]
        except Exception:
            # 쉼표로 구분된 경우
            return [tag.strip() for tag in val.split(',')]
    return val  # 이미 리스트면 그대로

# 태그 목록 전처리
def process_tags(tags):
    all_tags = []
    for tag_list in tags:
        for tag in tag_list:
            # 특수문자 제거
            all_tags.append(re.sub(r'[^0-9a-zA-Z가-힣]', '', tag))

    # 빈 문자열 제거
    all_tags = [tag for tag in list(set(all_tags)) if tag]
    return all_tags

# 전체 태그 개수 불러오기
def get_all_tags_len():
    temp_df = pd.read_csv(TRAIN_DATA_PATH, encoding='utf-8', low_memory=False)
    temp_df['tags'] = temp_df['tags'].map(safe_literal_eval)

    all_tags = process_tags(temp_df['tags'])

    return len(all_tags)

if __name__ == '__main__':
    model_name = 'monologg/kobert'

    KoBERTMultiClassfier(model_name, get_all_tags_len())
