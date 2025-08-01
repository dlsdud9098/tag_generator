"""
KoBERT 멀티라벨 분류기 완전한 학습 시스템
기존 코드를 기반으로 학습 파이프라인을 구현한 코드입니다.

주요 개선사항:
1. PyTorch Dataset 및 DataLoader 구현
2. 완전한 학습 루프 (훈련/검증)
3. 라벨 인코딩 및 처리 개선
4. 모델 저장/로드 기능
5. 성능 평가 및 로깅
"""

import torch
import torch.nn as nn
from transformers import AutoModel
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from kobert_transformers import get_kobert_model, get_distilkobert_model
from tokenization_kobert import KoBertTokenizer
from transformers import get_linear_schedule_with_warmup
import re
import ast
import numpy as np
import os
from tqdm import tqdm
import json
import pickle

# ================================================================================================
# 설정 및 상수
# ================================================================================================

TRAIN_DATA_PATH = 'datas/train_data.csv'
OUTPUT_DIR = 'outputs'
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, 'kobert_classifier.pth')
LABEL_ENCODER_PATH = os.path.join(OUTPUT_DIR, 'label_encoder.pkl')

# 하이퍼파라미터 설정
HYPERPARAMS = {
    'max_length': 128,          # 시퀀스 길이 (안정성 우선)
    'batch_size': 8,            # 배치 크기 (안정성과 성능 균형)
    'learning_rate': 2e-5,      # 학습률
    'epochs': 3,                # 에포크 수 증가 (더 좋은 성능)
    'dropout_rate': 0.2,        # 드롭아웃 비율
    'warmup_ratio': 0.1,        # 웜업 비율
    'weight_decay': 0.01,       # 가중치 감쇠
    'min_tag_frequency': 50,    # 태그 빈도 낮춤 (더 많은 라벨)
    'max_samples': 30000        # 샘플 수 (안정성 우선)
}

# ================================================================================================
# 모델 클래스 (기존 코드 개선)
# ================================================================================================

class KoBERTMultiClassfier(nn.Module):
    """
    KoBERT 기반 멀티라벨 분류기
    
    개선사항:
    - 가중치 초기화 자동 호출
    - 더 유연한 모델 구조
    - 디바이스 자동 처리
    """
    
    def __init__(self, model_name, num_labels, dropout_rate=0.1):
        super().__init__()
        print(f"모델 초기화 중: {model_name}")
        print(f"라벨 수: {num_labels}, 드롭아웃: {dropout_rate}")
        
        # KoBERT 모델 로드
        self.kobert = AutoModel.from_pretrained(model_name)
        
        # 드롭아웃 레이어 (과적합 방지)
        self.dropout = nn.Dropout(dropout_rate)
        
        # 분류 헤드 (768차원 → 라벨 수)
        self.classifier = nn.Linear(768, num_labels)
        
        # 가중치 초기화 자동 실행
        self._init_weights()
    
    def _init_weights(self):
        """
        분류 헤드의 가중치를 초기화하는 함수
        
        Xavier 초기화:
        - 입력과 출력의 분산을 균등하게 유지
        - 그래디언트 소실/폭발 문제 완화
        - 안정적인 학습 시작점 제공
        """
        print("분류 헤드 가중치 초기화 중...")
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
    
    def forward(self, input_ids, attention_mask, token_type_ids=None):
        """
        순전파 함수
        
        Args:
            input_ids: 토큰 ID 시퀀스 [batch_size, seq_len]
            attention_mask: 어텐션 마스크 [batch_size, seq_len]
            token_type_ids: 토큰 타입 ID (선택적) [batch_size, seq_len]
        
        Returns:
            각 라벨에 대한 확률 [batch_size, num_labels]
        """
        
        # 1. KoBERT로 텍스트 인코딩
        outputs = self.kobert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        # 2. [CLS] 토큰의 표현 추출 (문장 전체의 의미를 담고 있음)
        pooled_output = outputs.pooler_output  # [batch_size, 768]

        # 3. 드롭아웃 적용 (과적합 방지)
        pooled_output = self.dropout(pooled_output)

        # 4. 분류 레이어 통과
        logits = self.classifier(pooled_output)  # [batch_size, num_labels]

        # 5. Sigmoid 활성화 (멀티라벨: 각 라벨이 독립적으로 0~1 확률)
        return torch.sigmoid(logits)

# ================================================================================================
# 데이터 전처리 함수들 (기존 코드 개선)
# ================================================================================================

def adult_to_int(data):
    """성인 여부를 한국어 등급으로 변환"""
    if data == True or data == "True":
        return '전체이용가'
    else:
        return '19세이용가'

def safe_literal_eval(val):
    """
    안전한 태그 파싱 함수
    
    다양한 형태의 태그 데이터를 처리:
    - "['태그1', '태그2']" (리스트 문자열)
    - "태그1, 태그2" (쉼표 구분)
    - 이미 리스트인 경우
    """
    if isinstance(val, str):
        try:
            # 리스트 형태 문자열 파싱
            parsed = ast.literal_eval(val)
            # 각 태그에서 쉼표 제거
            return [i.replace(',', '').strip() for i in parsed]
        except Exception:
            # 쉼표로 구분된 경우
            return [tag.strip() for tag in val.split(',') if tag.strip()]
    return val if isinstance(val, list) else []

def process_tags(tags_series):
    """
    전체 태그 목록을 처리하고 정제하는 함수
    
    Args:
        tags_series: 태그 리스트들의 시리즈
    
    Returns:
        정제된 고유 태그 리스트
    """
    all_tags = []
    
    for tag_list in tags_series:
        if isinstance(tag_list, list):
            for tag in tag_list:
                if tag:  # 빈 문자열이 아닌 경우만
                    # 특수문자 제거 및 정제
                    cleaned_tag = re.sub(r'[^0-9a-zA-Z가-힣]', '', str(tag))
                    if cleaned_tag:  # 정제 후에도 내용이 있으면
                        all_tags.append(cleaned_tag)
    
    # 중복 제거 및 정렬
    unique_tags = sorted(list(set(all_tags)))
    print(f"전체 고유 태그 수: {len(unique_tags)}")
    
    return unique_tags

def process_data_csv(csv_path, max_len):
    """
    CSV 데이터를 전처리하고 토큰화하는 함수 (개선 버전)
    
    개선사항:
    - 토큰 ID 변환 추가
    - 어텐션 마스크 생성
    - 패딩 처리
    - 에러 처리 강화
    """
    
    print(f"CSV 파일 로딩 중: {csv_path}")
    
    # 1. 데이터 로딩
    df = pd.read_csv(csv_path, encoding='utf-8', low_memory=False)
    original_len = len(df)
    
    # 2. 필요한 컬럼만 선택
    required_columns = ['title', 'author', 'summary', 'genre', 'adult', 'tags']
    df = df[required_columns]
    
    # 3. 결측값 처리
    df['title'] = df['title'].fillna('')
    df['author'] = df['author'].fillna('작가미상')
    df['summary'] = df['summary'].fillna('')
    df['genre'] = df['genre'].fillna('기타')
    df['adult'] = df['adult'].map(adult_to_int)
    
    # 4. 태그 파싱
    print("태그 데이터 파싱 중...")
    df['tags'] = df['tags'].apply(safe_literal_eval)
    
    # 5. 빈 태그 제거 및 샘플 수 제한
    df = df[df['tags'].apply(lambda x: len(x) > 0)].reset_index(drop=True)
    print(f"빈 태그 제거: {original_len} → {len(df)} 개 샘플")
    
    # 메모리 절약을 위한 샘플 수 제한
    if len(df) > HYPERPARAMS['max_samples']:
        df = df.sample(n=HYPERPARAMS['max_samples'], random_state=42).reset_index(drop=True)
        print(f"샘플 수 제한: → {len(df)} 개 샘플")
    
    # 6. KoBERT 토크나이저 설정
    print("KoBERT 토크나이저 로딩 중...")
    tokenizer = KoBertTokenizer.from_pretrained('monologg/kobert')

    def tokenize_and_encode(text, max_length=max_len):
        """
        텍스트를 토큰화하고 모델 입력 형태로 인코딩
        
        개선사항:
        - 토큰 ID 변환 추가
        - 어텐션 마스크 생성
        - 적절한 패딩 처리
        """
        
        # 안전한 토큰화 및 인코딩
        try:
            encoded = tokenizer(
                str(text)[:256],  # 입력 텍스트 길이 (안정성 우선)
                truncation=True,
                padding='max_length',
                max_length=max_length,
                return_tensors=None
            )
        except Exception as e:
            print(f"토큰화 오류: {e}")
            # 오류 발생 시 기본값 반환
            encoded = {
                'input_ids': [tokenizer.cls_token_id] + [tokenizer.pad_token_id] * (max_length - 2) + [tokenizer.sep_token_id],
                'attention_mask': [1] + [0] * (max_length - 2) + [1]
            }
        
        return {
            'input_ids': encoded['input_ids'],
            'attention_mask': encoded['attention_mask'],
            'tokens': []  # 메모리 절약을 위해 토큰 저장 생략
        }
    
    # 7. 텍스트 결합
    print("텍스트 결합 및 토큰화 진행 중...")
    df['combined_text'] = (
        df['title'] + ' ' +
        df['author'] + ' ' +
        df['summary'] + ' ' +
        df['genre'] + ' ' +
        df['adult']
    )
    
    # 8. 토큰화 적용 (배치 처리로 메모리 최적화)
    tokenized_data = []
    batch_size = 1000  # 배치 크기 설정
    
    for i in tqdm(range(0, len(df), batch_size), desc="토큰화 진행"):
        batch_texts = df['combined_text'].iloc[i:i+batch_size]
        
        try:
            for text in batch_texts:
                tokenized_data.append(tokenize_and_encode(text))
        except Exception as e:
            print(f"토큰화 오류 (인덱스 {i}): {e}")
            # 오류 발생 시 해당 배치는 건너뛰고 계속 진행
            continue
            
        # 메모리 정리
        if i % (batch_size * 5) == 0:  # 5000개마다 가비지 컬렉션
            import gc
            gc.collect()
    
    # 9. 토큰화 결과를 데이터프레임에 추가 (길이 확인)
    if len(tokenized_data) != len(df):
        print(f"⚠️  토큰화된 데이터 수 불일치: {len(tokenized_data)} vs {len(df)}")
        # 토큰화된 데이터 수만큼 데이터프레임 조정
        df = df.iloc[:len(tokenized_data)].reset_index(drop=True)
    
    df['input_ids'] = [data['input_ids'] for data in tokenized_data]
    df['attention_mask'] = [data['attention_mask'] for data in tokenized_data] 
    df['tokens'] = [data['tokens'] for data in tokenized_data]
    
    print(f"전처리 완료: {len(df)} 개 샘플")
    return df

# ================================================================================================
# 라벨 인코딩 함수
# ================================================================================================

def prepare_label_encoder(df, min_frequency=5):
    """
    멀티라벨 인코더를 준비하고 빈도가 낮은 태그를 필터링
    
    Args:
        df: 태그가 포함된 데이터프레임
        min_frequency: 최소 태그 출현 빈도
    
    Returns:
        tuple: (필터링된 데이터프레임, 라벨 인코더)
    """
    
    print("라벨 인코딩 준비 중...")
    
    # 1. 모든 태그 수집 및 빈도 계산
    all_tags = []
    for tag_list in df['tags']:
        all_tags.extend(tag_list)
    
    tag_counts = pd.Series(all_tags).value_counts()
    print(f"총 고유 태그 수: {len(tag_counts)}")
    
    # 2. 빈도 기반 필터링
    frequent_tags = tag_counts[tag_counts >= min_frequency].index.tolist()
    print(f"빈도 {min_frequency} 이상 태그 수: {len(frequent_tags)}")
    print(f"제거될 태그 수: {len(tag_counts) - len(frequent_tags)}")
    
    # 3. 상위 태그 출력
    print("\n상위 20개 태그:")
    for i, (tag, count) in enumerate(tag_counts.head(20).items()):
        print(f"  {i+1:2d}. {tag}: {count}개")
    
    # 4. MultiLabelBinarizer 초기화
    mlb = MultiLabelBinarizer()
    mlb.fit([frequent_tags])
    
    # 5. 태그 필터링 및 빈 태그 제거
    def filter_tags(tags):
        """빈도가 낮은 태그 제거"""
        return [tag for tag in tags if tag in frequent_tags]
    
    df['filtered_tags'] = df['tags'].apply(filter_tags)
    
    # 필터링 후 빈 태그가 된 샘플 제거
    original_len = len(df)
    df = df[df['filtered_tags'].apply(len) > 0].reset_index(drop=True)
    print(f"태그 필터링 후: {original_len} → {len(df)} 개 샘플")
    
    return df, mlb

# ================================================================================================
# PyTorch Dataset 클래스
# ================================================================================================

class WebtoonDataset(Dataset):
    """
    웹툰/웹소설 데이터를 위한 PyTorch Dataset 클래스
    
    이 클래스는 전처리된 데이터를 배치 단위로 로딩할 수 있게 해줍니다.
    """
    
    def __init__(self, df, label_encoder, use_filtered_tags=True):
        """
        Args:
            df: 전처리된 데이터프레임
            label_encoder: MultiLabelBinarizer 객체
            use_filtered_tags: 필터링된 태그 사용 여부
        """
        self.df = df.reset_index(drop=True)
        self.label_encoder = label_encoder
        self.tag_column = 'filtered_tags' if use_filtered_tags else 'tags'
        
        print(f"Dataset 초기화: {len(self.df)} 개 샘플")
        print(f"사용할 태그 컬럼: {self.tag_column}")
    
    def __len__(self):
        """데이터셋 크기 반환"""
        return len(self.df)
    
    def __getitem__(self, idx):
        """
        특정 인덱스의 샘플 반환
        
        Args:
            idx: 샘플 인덱스
        
        Returns:
            dict: 모델 입력에 필요한 텐서들
        """
        
        # 해당 인덱스의 데이터 가져오기
        row = self.df.iloc[idx]
        
        # 태그를 멀티라벨 이진 벡터로 변환
        # 예: ['학원물', '판타지'] → [0, 1, 0, 1, 0, ...] (해당 위치만 1)
        labels = self.label_encoder.transform([row[self.tag_column]])[0]
        
        return {
            # 토큰 ID들 (정수 텐서)
            'input_ids': torch.tensor(row['input_ids'], dtype=torch.long),
            
            # 어텐션 마스크 (정수 텐서)
            'attention_mask': torch.tensor(row['attention_mask'], dtype=torch.long),
            
            # 라벨들 (실수 텐서, BCE Loss를 위해)
            'labels': torch.tensor(labels, dtype=torch.float),
            
            # 원본 텍스트 (디버깅용)
            'text': row['combined_text']
        }

# ================================================================================================
# 훈련 및 평가 함수들
# ================================================================================================

def train_epoch(model, train_loader, optimizer, scheduler, criterion, device, epoch):
    """
    한 에포크 동안 모델을 훈련하는 함수
    
    Args:
        model: 훈련할 모델
        train_loader: 훈련 데이터로더
        optimizer: 옵티마이저
        scheduler: 학습률 스케줄러
        criterion: 손실 함수
        device: 연산 디바이스
        epoch: 현재 에포크 번호
    
    Returns:
        float: 평균 훈련 손실
    """
    
    model.train()  # 훈련 모드 설정 (드롭아웃 활성화)
    total_loss = 0
    num_batches = len(train_loader)
    
    # 진행바 설정
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1} Training')
    
    for batch_idx, batch in enumerate(pbar):
        # 1. 데이터를 GPU로 이동
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        # 2. 그래디언트 초기화
        optimizer.zero_grad()
        
        # 3. 순전파: 모델 예측
        outputs = model(input_ids, attention_mask)
        
        # 4. 손실 계산: 예측값과 실제 라벨 간의 차이
        loss = criterion(outputs, labels)
        
        # 5. 역전파: 손실에 대한 그래디언트 계산
        loss.backward()
        
        # 6. 그래디언트 클리핑: 그래디언트 폭발 방지
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # 7. 파라미터 업데이트
        optimizer.step()
        scheduler.step()  # 학습률 스케줄링
        
        # 8. 손실 누적 및 진행바 업데이트
        total_loss += loss.item()
        current_lr = scheduler.get_last_lr()[0]
        
        # GPU 메모리 사용량 표시 (100배치마다)
        if batch_idx % 100 == 0 and torch.cuda.is_available():
            memory_used = torch.cuda.memory_allocated(0) / 1024**3
            memory_cached = torch.cuda.memory_reserved(0) / 1024**3
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Avg Loss': f'{total_loss/(batch_idx+1):.4f}',
                'LR': f'{current_lr:.2e}',
                'VRAM': f'{memory_used:.1f}/{memory_cached:.1f}GB'
            })
        else:
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Avg Loss': f'{total_loss/(batch_idx+1):.4f}',
                'LR': f'{current_lr:.2e}'
            })
    
    return total_loss / num_batches

def evaluate_model(model, val_loader, criterion, device, label_encoder):
    """
    검증 데이터로 모델 성능을 평가하는 함수
    
    Args:
        model: 평가할 모델
        val_loader: 검증 데이터로더
        criterion: 손실 함수
        device: 연산 디바이스
        label_encoder: 라벨 인코더
    
    Returns:
        dict: 평가 결과 (손실, F1 점수 등)
    """
    
    model.eval()  # 평가 모드 (드롭아웃 비활성화)
    total_loss = 0
    all_predictions = []
    all_labels = []
    all_probabilities = []
    
    print("검증 평가 중...")
    
    # 그래디언트 계산 비활성화 (메모리 절약)
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validation'):
            # 데이터를 GPU로 이동
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # 순전파
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            # 예측값 수집
            probabilities = outputs.cpu().numpy()
            predictions = (probabilities > 0.2).astype(int)  # 임계값 0.5
            
            all_predictions.extend(predictions)
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities)
    
    # 성능 지표 계산
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    
    # F1 점수 계산
    f1_micro = f1_score(all_labels, all_predictions, average='micro', zero_division=0)
    f1_macro = f1_score(all_labels, all_predictions, average='macro', zero_division=0)
    f1_weighted = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)
    
    # 라벨별 성능 분석
    label_names = label_encoder.classes_
    label_f1_scores = f1_score(all_labels, all_predictions, average=None, zero_division=0)
    
    # 상위/하위 성능 라벨 찾기
    top_5_indices = np.argsort(label_f1_scores)[-5:]
    bottom_5_indices = np.argsort(label_f1_scores)[:5]
    
    print("\n=== 검증 결과 ===")
    print(f"검증 손실: {total_loss/len(val_loader):.4f}")
    print(f"F1 Micro: {f1_micro:.4f}")
    print(f"F1 Macro: {f1_macro:.4f}")
    print(f"F1 Weighted: {f1_weighted:.4f}")
    
    print("\n상위 5개 성능 라벨:")
    for idx in reversed(top_5_indices):
        print(f"  {label_names[idx]}: {label_f1_scores[idx]:.4f}")
    
    print("\n하위 5개 성능 라벨:")
    for idx in bottom_5_indices:
        print(f"  {label_names[idx]}: {label_f1_scores[idx]:.4f}")
    
    model.train()  # 다시 훈련 모드로 전환
    
    return {
        'loss': total_loss / len(val_loader),
        'f1_micro': f1_micro,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'label_f1_scores': label_f1_scores,
        'predictions': all_predictions,
        'probabilities': all_probabilities
    }

def save_model(model, label_encoder, hyperparams, save_path, encoder_path):
    """
    모델과 라벨 인코더를 저장하는 함수
    
    Args:
        model: 저장할 모델
        label_encoder: 라벨 인코더
        hyperparams: 하이퍼파라미터
        save_path: 모델 저장 경로
        encoder_path: 인코더 저장 경로
    """
    
    print(f"모델 저장 중: {save_path}")
    
    # 모델 상태 저장
    torch.save({
        'model_state_dict': model.state_dict(),
        'hyperparams': hyperparams,
        'num_labels': len(label_encoder.classes_),
        'label_classes': label_encoder.classes_.tolist()
    }, save_path)
    
    # 라벨 인코더 저장
    print(f"라벨 인코더 저장 중: {encoder_path}")
    with open(encoder_path, 'wb') as f:
        pickle.dump(label_encoder, f)
    
    print("저장 완료!")

# ================================================================================================
# 메인 훈련 함수
# ================================================================================================

def main_training():
    """
    전체 훈련 파이프라인을 실행하는 메인 함수
    
    전체 과정:
    1. 데이터 로딩 및 전처리
    2. 라벨 인코딩
    3. 데이터 분할
    4. 모델 초기화
    5. 훈련 루프
    6. 모델 저장
    """
    
    print("=" * 60)
    print("    KoBERT 멀티라벨 분류기 훈련 시작")
    print("=" * 60)
    
    # 출력 디렉토리 생성
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. 데이터 전처리
    print("\n1️⃣  데이터 전처리 시작...")
    df = process_data_csv(TRAIN_DATA_PATH, HYPERPARAMS['max_length'])
    
    if len(df) == 0:
        print("❌ 처리할 수 있는 데이터가 없습니다.")
        return
    
    # 2. 라벨 인코딩
    print("\n2️⃣  라벨 인코딩 시작...")
    df, label_encoder = prepare_label_encoder(df, HYPERPARAMS['min_tag_frequency'])
    num_labels = len(label_encoder.classes_)
    
    print(f"최종 라벨 수: {num_labels}")
    
    # 3. 데이터 분할 (훈련:검증 = 8:2)
    print("\n3️⃣  데이터 분할...")
    train_df, val_df = train_test_split(
        df, 
        test_size=0.2, 
        random_state=42,
        shuffle=True
    )
    
    print(f"훈련 데이터: {len(train_df)} 개")
    print(f"검증 데이터: {len(val_df)} 개")
    
    # 4. 데이터셋 및 데이터로더 생성
    print("\n4️⃣  데이터셋 생성...")
    train_dataset = WebtoonDataset(train_df, label_encoder)
    val_dataset = WebtoonDataset(val_df, label_encoder)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=HYPERPARAMS['batch_size'],
        shuffle=True,
        num_workers=2,   # 멀티프로세싱 활성화 (데이터 로딩 속도 향상)
        pin_memory=True, # GPU 메모리 핀 활성화 (전송 속도 향상)
        persistent_workers=True  # 워커 재사용
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=HYPERPARAMS['batch_size'],  # 동일한 배치 크기 (안정성)
        shuffle=False,
        num_workers=2,   # 멀티프로세싱 활성화
        pin_memory=True, # GPU 메모리 핀 활성화
        persistent_workers=True  # 워커 재사용
    )
    
    # 5. 모델 초기화
    print("\n5️⃣  모델 초기화...")
    model = KoBERTMultiClassfier(
        model_name='monologg/kobert',
        num_labels=num_labels,
        dropout_rate=HYPERPARAMS['dropout_rate']
    )
    
    # GPU 설정 및 메모리 모니터링
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"사용 디바이스: {device}")
    
    if torch.cuda.is_available():
        # GPU 메모리 정보 출력
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU 총 메모리: {gpu_memory:.1f} GB")
        
        # 메모리 사용량 최적화 설정
        torch.cuda.empty_cache()  # 캐시 정리
        torch.backends.cudnn.benchmark = True  # cuDNN 최적화
        
    model.to(device)
    
    # 모델 파라미터 수 확인
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"총 파라미터 수: {total_params:,}")
    print(f"학습 가능한 파라미터 수: {trainable_params:,}")
    
    # 6. 옵티마이저 및 스케줄러 설정
    print("\n6️⃣  옵티마이저 설정...")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=HYPERPARAMS['learning_rate'],
        weight_decay=HYPERPARAMS['weight_decay']
    )
    
    # 손실 함수 (멀티라벨용)
    criterion = nn.BCELoss()
    
    # 학습률 스케줄러
    total_steps = len(train_loader) * HYPERPARAMS['epochs']
    warmup_steps = int(total_steps * HYPERPARAMS['warmup_ratio'])
    
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    print(f"총 훈련 스텝: {total_steps}")
    print(f"웜업 스텝: {warmup_steps}")
    
    # 7. 훈련 루프
    print("\n7️⃣  모델 훈련 시작...")
    best_f1 = 0
    training_history = []
    
    for epoch in range(HYPERPARAMS['epochs']):
        print(f"\n{'='*20} Epoch {epoch+1}/{HYPERPARAMS['epochs']} {'='*20}")
        
        # 훈련
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, criterion, device, epoch
        )
        
        # 검증
        val_results = evaluate_model(
            model, val_loader, criterion, device, label_encoder
        )
        
        # 결과 기록
        epoch_result = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_results['loss'],
            'val_f1_micro': val_results['f1_micro'],
            'val_f1_macro': val_results['f1_macro']
        }
        training_history.append(epoch_result)
        
        print(f"\nEpoch {epoch+1} 결과:")
        print(f"  훈련 손실: {train_loss:.4f}")
        print(f"  검증 손실: {val_results['loss']:.4f}")
        print(f"  검증 F1 (Micro): {val_results['f1_micro']:.4f}")
        print(f"  검증 F1 (Macro): {val_results['f1_macro']:.4f}")
        
        # 최고 성능 모델 저장
        if val_results['f1_macro'] > best_f1:
            best_f1 = val_results['f1_macro']
            print(f"  🎉 새로운 최고 성능! F1 Macro: {best_f1:.4f}")
            save_model(model, label_encoder, HYPERPARAMS, MODEL_SAVE_PATH, LABEL_ENCODER_PATH)
    
    # 8. 훈련 히스토리 저장
    print("\n8️⃣  훈련 결과 저장...")
    history_path = os.path.join(OUTPUT_DIR, 'training_history.json')
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(training_history, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*60}")
    print("✅ 훈련 완료!")
    print(f"📊 최고 F1 Macro 점수: {best_f1:.4f}")
    print(f"💾 모델 저장 위치: {MODEL_SAVE_PATH}")
    print(f"📈 훈련 히스토리: {history_path}")
    print(f"{'='*60}")

# ================================================================================================
# 실행 부분
# ================================================================================================

if __name__ == '__main__':
    """
    스크립트 실행 시 메인 훈련 함수 호출
    
    사용법:
    1. TRAIN_DATA_PATH에 올바른 CSV 파일 경로 설정
    2. HYPERPARAMS에서 하이퍼파라미터 조정 (필요시)
    3. python train.py 실행
    """
    
    # 파일 존재 여부 확인
    if not os.path.exists(TRAIN_DATA_PATH):
        print(f"❌ 훈련 데이터 파일을 찾을 수 없습니다: {TRAIN_DATA_PATH}")
        print("파일 경로를 확인하고 다시 시도해주세요.")
    else:
        # 하이퍼파라미터 출력
        print("설정된 하이퍼파라미터:")
        for key, value in HYPERPARAMS.items():
            print(f"  {key}: {value}")
        
        # 메인 훈련 실행
        main_training()