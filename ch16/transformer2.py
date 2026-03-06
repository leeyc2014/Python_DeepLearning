import numpy as np
import json
import torch
import evaluate
from datasets import Dataset, DatasetDict
from transformers import (
    BartForConditionalGeneration,
    PreTrainedTokenizerFast,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
)


# ============================================================================
# 1. 설정 및 초기화
# ============================================================================


class KoBARTFineTuningConfig:
    # 모델 설정
    MODEL_NAME = "gogamza/kobart-base-v2"  # 한국어 BART 모델

    # 훈련 하이퍼파라미터
    NUM_EPOCHS = 3
    BATCH_SIZE = 8
    LEARNING_RATE = 2e-5
    WARMUP_STEPS = 500
    MAX_SOURCE_LENGTH = 512  # 입력 텍스트 최대 길이
    MAX_TARGET_LENGTH = 128  # 출력 텍스트 최대 길이

    # 출력 설정
    OUTPUT_DIR = "./kobart-finetuned"
    LOGGING_DIR = "./logs"

    # 평가 설정
    EVAL_STEPS = 500
    SAVE_STEPS = 500
    LOGGING_STEPS = 100

    # 생성 설정 (추론 시)
    NUM_BEAMS = 4
    MAX_GENERATION_LENGTH = 128
    EARLY_STOPPING = True


# ============================================================================
# 2. 데이터셋 준비 및 전처리
# ============================================================================
def load_custom_dataset(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    dataset_dict = DatasetDict(
        {
            split: Dataset.from_list(data[split])
            for split in ["train", "validation", "test"]
        }
    )

    return dataset_dict


# ============================================================================
# 3. 토크나이저 및 모델 로드
# ============================================================================
def load_tokenizer_and_model(model_name=None):
    if model_name is None:
        model_name = KoBARTFineTuningConfig.MODEL_NAME

    print(f"모델 로딩 중: {model_name}")

    # 토크나이저 로드
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_name)

    # 모델 로드
    model = BartForConditionalGeneration.from_pretrained(model_name)

    print(f"토크나이저 어휘 크기: {len(tokenizer)}")
    print(f"모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")

    return tokenizer, model


# ============================================================================
# 4. 데이터 전처리 함수
# ============================================================================
def preprocess_function(
    examples,
    tokenizer,
    max_source_length,
    max_target_length,
):

    # 입력 텍스트 (document) 토큰화
    model_inputs = tokenizer(
        examples["document"],
        max_length=max_source_length,
        truncation=True,
        padding="max_length",
        return_token_type_ids=False,  # BART는 token_type_ids를 사용하지 않음
    )

    # 타겟 텍스트 (summary) 토큰화
    # 최신 transformers에서는 text_target 인자 사용 (as_target_tokenizer 대신)
    labels = tokenizer(
        text_target=examples["summary"],
        max_length=max_target_length,
        truncation=True,
        padding="max_length",
    )

    # labels를 model_inputs에 추가
    model_inputs["labels"] = labels["input_ids"]

    # token_type_ids가 있다면 제거 (BART는 사용하지 않음)
    if "token_type_ids" in model_inputs:
        del model_inputs["token_type_ids"]

    return model_inputs


def prepare_dataset(dataset, tokenizer):
    config = KoBARTFineTuningConfig

    # 각 split에 대해 전처리 적용
    tokenized_dataset = dataset.map(
        lambda examples: preprocess_function(
            examples, tokenizer, config.MAX_SOURCE_LENGTH, config.MAX_TARGET_LENGTH
        ),
        batched=True,
        remove_columns=dataset["train"].column_names,  # 원본 컬럼 제거
    )

    return tokenized_dataset


# ============================================================================
# 5. 평가 메트릭 설정
# ============================================================================


def compute_metrics(eval_pred, tokenizer):
    # ROUGE 메트릭 로드
    rouge = evaluate.load("rouge")

    predictions, labels = eval_pred

    # 디코딩 (패딩 토큰 제거)
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)

    # labels에서 -100 (무시할 토큰)을 pad_token_id로 변환
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # ROUGE 점수 계산
    result = rouge.compute(
        predictions=decoded_preds, references=decoded_labels, use_stemmer=True
    )

    # 점수를 백분율로 변환
    result = {k: round(v * 100, 4) for k, v in result.items()}

    return result


# ============================================================================
# 6. 훈련 설정 및 실행
# ============================================================================


def setup_training_args(output_dir=None):
    config = KoBARTFineTuningConfig

    if output_dir is None:
        output_dir = config.OUTPUT_DIR

    training_args = Seq2SeqTrainingArguments(
        # 출력 설정
        output_dir=output_dir,
        logging_dir=config.LOGGING_DIR,
        # 훈련 설정
        num_train_epochs=config.NUM_EPOCHS,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        learning_rate=config.LEARNING_RATE,
        warmup_steps=config.WARMUP_STEPS,
        # 평가 및 저장 설정
        eval_strategy="steps",  # 최신 transformers에서는 eval_strategy 사용
        eval_steps=config.EVAL_STEPS,
        save_strategy="steps",  # 저장 전략도 명시적으로 설정
        save_steps=config.SAVE_STEPS,
        logging_steps=config.LOGGING_STEPS,
        # 최적화 설정
        gradient_accumulation_steps=2,
        fp16=torch.cuda.is_available(),  # GPU가 있으면 mixed precision 사용
        # MPS(Metal) 환경에서는 multiprocessing이 제대로 작동하지 않으므로 0으로 설정
        dataloader_num_workers=0 if torch.backends.mps.is_available() else 4,
        # MPS 환경에서는 pin_memory를 비활성화하여 경고 제거
        dataloader_pin_memory=False if torch.backends.mps.is_available() else True,
        # 모델 저장 설정
        save_total_limit=3,  # 최대 3개의 체크포인트만 유지
        load_best_model_at_end=True,
        metric_for_best_model="rouge1",  # ROUGE-1 점수를 기준으로 최적 모델 선택
        # 생성 설정
        predict_with_generate=True,  # 평가 시 생성된 텍스트로 메트릭 계산
        # 기타 설정
        report_to="tensorboard",  # TensorBoard 로깅
        remove_unused_columns=False,
    )

    return training_args


def train_kobart(
    dataset=None,
    model_name=None,
    output_dir=None,
    use_sample_data=True,
    json_file=None,
):
    if dataset is None:
        dataset = load_custom_dataset(json_file)

    print(f"  훈련 데이터: {len(dataset['train'])}개")
    print(f"  검증 데이터: {len(dataset['validation'])}개")
    print(f"  테스트 데이터: {len(dataset['test'])}개")

    # 2. 토크나이저 및 모델 로드
    tokenizer, model = load_tokenizer_and_model(model_name)

    # 3. 데이터 전처리
    tokenized_dataset = prepare_dataset(dataset, tokenizer)

    # 4. 데이터 콜레이터 설정
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=model, padding=True
    )

    # 5. 훈련 인자 설정
    training_args = setup_training_args(output_dir)

    # 6. Trainer 생성
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        data_collator=data_collator,
        processing_class=tokenizer,  # 최신 transformers에서는 processing_class 사용
        compute_metrics=lambda eval_pred: compute_metrics(eval_pred, tokenizer),
    )

    # 7. 훈련 실행
    print("\n[7단계] 훈련 시작...")
    train_result = trainer.train()

    # 8. 최종 평가
    eval_results = trainer.evaluate(tokenized_dataset["test"])
    print(f"\n테스트 세트 평가 결과:")
    for key, value in eval_results.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")

    # 9. 모델 저장
    print(f"\n[9단계] 모델 저장 중: {training_args.output_dir}")
    trainer.save_model()
    tokenizer.save_pretrained(training_args.output_dir)

    print("\n파인튜닝 완료!")

    return trainer, tokenizer, model


# ============================================================================
# 7. 추론 함수
# ============================================================================


def generate_summary(
    model,
    tokenizer,
    text,
    max_length=None,
    num_beams=None,
):
    config = KoBARTFineTuningConfig

    if max_length is None:
        max_length = config.MAX_TARGET_LENGTH
    if num_beams is None:
        num_beams = config.NUM_BEAMS

    # 입력 토큰화
    inputs = tokenizer(
        text,
        max_length=config.MAX_SOURCE_LENGTH,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
        return_token_type_ids=False,  # BART는 token_type_ids를 사용하지 않음
    )

    # GPU로 이동
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # token_type_ids가 있다면 제거 (BART는 사용하지 않음)
    if "token_type_ids" in inputs:
        del inputs["token_type_ids"]

    # 요약 생성
    model.eval()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=config.EARLY_STOPPING,
            no_repeat_ngram_size=2,  # 반복 방지
            repetition_penalty=1.2,  # 반복 페널티
        )

    # 디코딩
    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    return summary


def load_finetuned_model(model_path):
    print(f"파인튜닝된 모델 로드 중: {model_path}")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path)
    model = BartForConditionalGeneration.from_pretrained(model_path)
    return tokenizer, model


# ============================================================================
# 8. 메인 실행 함수
# ============================================================================

if __name__ == "__main__":
    # 랜덤 시드 설정
    torch.manual_seed(42)
    np.random.seed(42)

    # GPU 사용 가능 여부 확인
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"사용 장치: {device}")

    # JSON 파일 경로 설정
    json_file = "기형도-시집.json"

    # 파인튜닝 실행 (JSON 파일 사용)
    trainer, tokenizer, model = train_kobart(json_file=json_file, use_sample_data=False)

    # 추론 테스트
    print("\n" + "=" * 60)
    print("추론 테스트")
    print("=" * 60)

    # 시집에서 샘플 텍스트 사용
    test_text = (
        "아침 저녁으로 샛강에 자욱이 안개가 낀다. "
        "이 읍에 처음 와본 사람은 누구나 거대한 안개의 강을 거쳐야 한다. "
        "앞서간 일행들이 천천히 지워질 때까지 쓸쓸한 가축들처럼 그들은 "
        "그 긴 방죽 위에 서 있어야 한다. 문득 저 홀로 안개의 빈 구멍 속에 "
        "갇혀 있음을 느끼고 경악할 때까지."
    )

    print(f"\n원본 텍스트:\n{test_text}\n")

    summary = generate_summary(model, tokenizer, test_text)
    print(f"생성된 요약:\n{summary}\n")
