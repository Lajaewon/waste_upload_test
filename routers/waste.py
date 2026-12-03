"""
routers/waste.py
----------------
쓰레기 이미지 업로드, YOLO 판별, 박스 이미지 다운로드,
그리고 Android-FastAPI 간 객체별 사용자 응답 수신 및 분리배출 가이드 통신 API를
전담하는 라우터 모듈입니다.
"""

from pathlib import Path
from typing import List, Optional
from uuid import uuid4
import json
import logging
import mimetypes

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# YOLO 추론 전담 서비스 모듈 import
from yolo_service import predict_waste

# LLM 분리배출 가이드 생성 서비스 및 예외 import
from llm_service import (
    generate_multi_object_guide,
    generate_chat_answer,
    LLMNotConfiguredError,
    LLMCallError,
)

# 로깅 설정
logger = logging.getLogger("WasteRouter")

# 라우터 생성 (prefix="/api" 설정으로 모든 경로는 /api/... 로 매핑됩니다)
router = APIRouter(prefix="/api", tags=["Waste Detection"])

# ==========================================
# 디렉터리 및 경로 설정
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "best.pt"

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
}

CHAT_MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10MB
CHAT_DEFAULT_IMAGE_QUESTION = "사진 속 물건의 분리배출 방법을 알려 주세요."
CHAT_ALLOWED_MIME_MAP = {
    "image/jpeg": "image/jpeg",
    "image/jpg": "image/jpeg",
    "image/png": "image/png",
    "image/webp": "image/webp",
}
CHAT_ALLOWED_EXTENSIONS = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


# ==========================================
# Pydantic 요청 및 응답 데이터 모델
# ==========================================
class WasteGuideObjectRequest(BaseModel):
    """개별 객체에 대한 사용자 상태 응답 모델"""
    prediction_index: int = Field(
        ...,
        ge=0,
        description="YOLO predictions 배열의 인덱스 (0 이상의 정수)"
    )
    is_contaminated: bool = Field(
        ...,
        description="음식물 및 이물질 오염 여부 (Boolean)"
    )
    has_remaining_contents: bool = Field(
        ...,
        description="내용물 잔여 여부 (Boolean)"
    )


class WasteGuideRequest(BaseModel):
    """분리배출 가이드 생성/통신 요청 스키마 (객체별 배열 방식)"""
    filename: str = Field(
        ...,
        description="기존 /api/upload 에서 서버가 반환한 원본 이미지 파일명 (예: waste_abc123.jpg)"
    )
    objects: List[WasteGuideObjectRequest] = Field(
        ...,
        description="탐지된 각 객체별 사용자 상태 응답 목록"
    )
    region: Optional[str] = Field(
        None,
        description="사용자의 현재 지역 정보 (예: 목포시, 미연동 시 null)"
    )


class WasteGuideObjectResponse(BaseModel):
    """개별 객체별 자연어 분리배출 가이드 응답 모델"""
    prediction_index: int = Field(..., ge=0, description="YOLO predictions 배열의 인덱스")
    waste_type: str = Field(..., description="폐기물 분류 명칭 (예: 플라스틱, 유리, 캔)")
    confidence: float = Field(..., description="AI 모델 판별 신뢰도 (0.0 ~ 1.0)")
    is_contaminated: bool = Field(..., description="사용자가 확인한 오염 여부")
    has_remaining_contents: bool = Field(..., description="사용자가 확인한 내용물 잔여 여부")
    answer: str = Field(..., description="Gemini가 생성한 객체별 맞춤 자연어 분리배출 안내문")


class WasteGuideResponse(BaseModel):
    """분리배출 가이드 전체 응답 스키마 (Android WasteGuideResponse.kt 호환)"""
    success: bool = Field(..., description="처리 성공 여부")
    waste_type: str = Field(..., description="검출된 폐기물 종류 목록 (중복 제거)")
    objects: List[WasteGuideObjectResponse] = Field(default_factory=list, description="각 탐지 객체별 분리배출 가이드 목록")
    message: str = Field(..., description="처리 상태 및 안내 메시지")


class WasteChatResponse(BaseModel):
    """Android AI 채팅 탭 응답 스키마"""
    answer: str = Field(..., description="Gemini가 생성한 한국어 분리배출 안내 답변")


# ==========================================
# 1. 이미지 업로드 및 쓰레기 판별 API
# ==========================================
@router.post("/upload")
async def upload_and_detect_waste(
    file: UploadFile = File(...)
):
    """
    안드로이드 앱에서 multipart/form-data 형태로 전송된 이미지를 수신하여:
    1. uploads/ 폴더에 원본 파일 저장
    2. 로드된 YOLO 모델로 쓰레기 판별 및 바운딩 박스가 그려진 이미지 생성
    3. 결과 JSON 및 박스 이미지 파일명을 반환
    """
    # 1. 파일 MIME 타입 검증
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="이미지 파일만 업로드할 수 있습니다."
        )

    # 2. 파일 확장자 검증
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"지원하지 않는 이미지 형식입니다. ({', '.join(ALLOWED_EXTENSIONS)} 지원)"
        )

    # 3. 고유 파일명 생성 및 원본 저장
    saved_filename = f"waste_{uuid4().hex}{extension}"
    saved_path = UPLOAD_DIR / saved_filename
    file_size = 0

    try:
        with saved_path.open("wb") as output_file:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                output_file.write(chunk)
                file_size += len(chunk)

    except Exception as e:
        if saved_path.exists():
            saved_path.unlink()
        logger.error(f"이미지 저장 오류: {e}")
        raise HTTPException(
            status_code=500,
            detail="이미지 저장 중 오류가 발생했습니다."
        ) from e
    finally:
        await file.close()

    # 4. YOLO 모델을 통한 쓰레기 판별 및 박스 이미지 생성
    prediction_result = None
    annotated_filename = None
    annotated_image_url = None

    try:
        if MODEL_PATH.exists():
            # YOLO 추론 실행 및 박스 그려진 이미지 저장 (save_annotated=True)
            prediction_result = predict_waste(saved_path, conf_threshold=0.25, save_annotated=True)
            annotated_filename = prediction_result.get("annotated_filename")

            if annotated_filename:
                annotated_image_url = f"/api/annotated/{annotated_filename}"

            # 콘솔 터미널에 판별 결과 출력
            if prediction_result.get("detected"):
                top = prediction_result["top_prediction"]
                logger.info("=" * 50)
                logger.info("🎯 [AI 쓰레기 판별 완료]")
                logger.info(f"   - 원본 파일명 : {saved_filename}")
                logger.info(f"   - 박스 파일명 : {annotated_filename}")
                logger.info(f"   - 최우선 분류 : {top['class_name']} ({top['confidence'] * 100:.1f}%)")
                logger.info(f"   - 감지 개수   : {prediction_result['total_count']}개")
                logger.info("=" * 50)
            else:
                logger.info(f"🎯 [AI 판별 결과] 감지된 쓰레기가 없습니다. (파일명: {saved_filename})")

            # 판별 결과를 uploads 폴더에 .json 파일로도 저장
            json_path = saved_path.with_suffix(".json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(prediction_result, f, ensure_ascii=False, indent=2)

        else:
            logger.warning("모델 파일(models/best.pt)이 없어 AI 판별을 건너뜁니다.")
    except Exception as e:
        logger.error(f"YOLO 판별 중 오류 발생: {e}")
        prediction_result = {
            "error": "AI 판별 도중 오류가 발생했습니다.",
            "details": str(e)
        }

    # 5. 최종 응답 JSON 구성
    return {
        "success": True,
        "filename": saved_filename,
        "annotatedFilename": annotated_filename,
        "annotatedImageUrl": annotated_image_url,
        "originalFilename": file.filename,
        "contentType": file.content_type,
        "sizeBytes": file_size,
        "prediction": prediction_result,
        "message": "사진 업로드 및 쓰레기 판별이 완료되었습니다."
    }


# ==========================================
# 2. 기존 업로드된 이미지 재판별 API
# ==========================================
@router.post("/predict/{filename}")
async def predict_existing_image(
    filename: str,
    conf: float = 0.25
):
    """
    이미 업로드되어 있는 이미지 파일명을 받아 다시 YOLO 판별 및 박스 이미지를 생성합니다.
    """
    target_path = UPLOAD_DIR / filename
    if not target_path.exists():
        raise HTTPException(
            status_code=404,
            detail="요청한 이미지 파일을 찾을 수 없습니다."
        )

    try:
        prediction_result = predict_waste(target_path, conf_threshold=conf, save_annotated=True)
        annotated_filename = prediction_result.get("annotated_filename")
        annotated_image_url = f"/api/annotated/{annotated_filename}" if annotated_filename else None

        return {
            "success": True,
            "filename": filename,
            "annotatedFilename": annotated_filename,
            "annotatedImageUrl": annotated_image_url,
            "prediction": prediction_result
        }
    except Exception as e:
        logger.error(f"재판별 오류: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"판별 중 오류 발생: {str(e)}"
        )


# ==========================================
# 3. 바운딩 박스 이미지 다운로드/조회 API
# ==========================================
@router.get("/annotated/{filename}")
async def get_annotated_image(filename: str):
    """
    안드로이드 앱에서 바운딩 박스가 그려진 이미지를 다운로드하거나
    ImageView(Glide/Coil)에 표시할 때 사용하는 파일 스트리밍 엔드포인트
    """
    # 1. 파일명 경로 조작(..) 방지 검증
    if Path(filename).name != filename:
        raise HTTPException(
            status_code=400,
            detail="잘못된 파일명입니다."
        )

    # 2. 허용된 이미지 확장자 확인
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="지원하지 않는 이미지 형식입니다."
        )

    # 3. 실제 이미지 저장 경로 계산
    image_path = (UPLOAD_DIR / filename).resolve()

    # 4. uploads 디렉터리 밖의 파일 접근 차단 (Directory Traversal 방지)
    if image_path.parent != UPLOAD_DIR.resolve():
        raise HTTPException(
            status_code=400,
            detail="잘못된 파일 경로입니다."
        )

    # 5. 이미지 파일 존재 여부 확인
    if not image_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="분석된 이미지를 찾을 수 없습니다."
        )

    # 6. 이미지 MIME 타입 확인 (image/jpeg 등)
    media_type = (
        mimetypes.guess_type(filename)[0]
        or "application/octet-stream"
    )

    # 7. 이미지 파일 바이너리를 HTTP 응답으로 반환
    return FileResponse(
        path=image_path,
        media_type=media_type,
        filename=filename
    )


# ==========================================
# 4. Android - FastAPI 객체별 사용자 응답 수신 및 분리배출 가이드 통신 API
# ==========================================
@router.post("/guide", response_model=WasteGuideResponse)
async def process_waste_guide(
    request: WasteGuideRequest
):
    """
    Android에서 전달한 객체별 사용자 응답(오염 여부, 내용물 잔여 여부, 지역)을 수신하고,
    기존 YOLO 분석 결과(predictions 배열)와 1:1로 매핑 및 검증한 뒤 성공 응답을 반환합니다.
    (현재는 통신 검증 단계로, 실제 LLM은 호출하지 않습니다)

    - 422: 요청 데이터 형식 불일치 (Pydantic 자동 처리)
    - 400: 파일명 경로 조작 시도, YOLO 미탐지, 객체 수 불일치, 중복/범위초과 인덱스 등
    - 404: 원본 이미지 파일 또는 YOLO 분석 JSON이 존재하지 않는 경우
    - 200: 정상 수신 및 객체별 데이터 연결 완료
    """
    filename = request.filename.strip()

    # 1. 파일명 경로 조작(Path Traversal) 방지 검증
    if Path(filename).name != filename:
        raise HTTPException(
            status_code=400,
            detail="잘못된 파일명 형식입니다."
        )

    # 2. uploads 디렉터리 내 실제 원본 이미지 파일 존재 여부 확인
    image_path = (UPLOAD_DIR / filename).resolve()
    if image_path.parent != UPLOAD_DIR.resolve():
        raise HTTPException(
            status_code=400,
            detail="잘못된 파일 경로입니다."
        )

    if not image_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"서버 uploads 디렉터리에 해당 이미지 파일이 존재하지 않습니다: {filename}"
        )

    # 3. 동일한 파일명에 대응하는 YOLO 분석 결과 JSON 파일 확인 (.jpg -> .json)
    json_path = image_path.with_suffix(".json")
    if not json_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"해당 이미지에 대응하는 YOLO 분석 결과 JSON 파일이 존재하지 않습니다: {json_path.name}"
        )

    # 4. 기존 YOLO 분석 결과 JSON 읽기 및 검증
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            yolo_data = json.load(f)
    except Exception as e:
        logger.error(f"YOLO 분석 JSON 파일 읽기 실패 ({json_path.name}): {e}")
        raise HTTPException(
            status_code=500,
            detail="YOLO 분석 결과 파일을 읽는 도중 오류가 발생했습니다."
        ) from e

    # YOLO 객체 미탐지 또는 predictions 배열 누락 상황 검증
    yolo_predictions = yolo_data.get("predictions", [])
    if not yolo_data.get("detected") or not yolo_predictions:
        logger.warning(f"YOLO 객체 미탐지 이미지에 대한 가이드 요청 차단: {filename}")
        raise HTTPException(
            status_code=400,
            detail="YOLO 모델에서 탐지된 폐기물 객체가 없습니다. 사진을 다시 촬영해 주세요."
        )

    detected_count = len(yolo_predictions)
    user_objects = request.objects
    user_count = len(user_objects)

    # 5. 객체별 데이터 검증 (객체 수, 인덱스 중복, 유효 범위, 누락 여부)
    if user_count != detected_count:
        logger.warning(f"객체 수 불일치: YOLO 탐지={detected_count}개, 사용자 응답={user_count}개 (파일: {filename})")
        raise HTTPException(
            status_code=400,
            detail=f"YOLO 탐지 객체 수와 사용자 응답 객체 수가 일치하지 않습니다. (탐지: {detected_count}개, 응답: {user_count}개)"
        )

    seen_indices = set()
    duplicate_indices = set()
    invalid_indices = []

    for obj in user_objects:
        idx = obj.prediction_index
        if idx < 0 or idx >= detected_count:
            invalid_indices.append(idx)
        if idx in seen_indices:
            duplicate_indices.add(idx)
        seen_indices.add(idx)

    if duplicate_indices:
        logger.warning(f"중복된 prediction_index 감지: {sorted(list(duplicate_indices))} (파일: {filename})")
        raise HTTPException(
            status_code=400,
            detail=f"중복된 객체 인덱스(prediction_index)가 존재합니다: {sorted(list(duplicate_indices))}"
        )

    if invalid_indices:
        logger.warning(f"범위를 벗어난 prediction_index 감지: {invalid_indices} (파일: {filename})")
        raise HTTPException(
            status_code=400,
            detail=f"존재하지 않는 객체 인덱스입니다: {invalid_indices} (유효 인덱스 범위: 0 ~ {detected_count - 1})"
        )

    missing_indices = set(range(detected_count)) - seen_indices
    if missing_indices:
        logger.warning(f"응답이 누락된 prediction_index: {sorted(list(missing_indices))} (파일: {filename})")
        raise HTTPException(
            status_code=400,
            detail=f"사용자 응답이 누락된 객체 인덱스가 있습니다: {sorted(list(missing_indices))}"
        )

    # 인덱스 기준 빠른 조회를 위한 매핑 딕셔너리 생성
    user_obj_map = {obj.prediction_index: obj for obj in user_objects}

    # 6. 객체별 연결 및 상세 로그 출력
    log_lines = [
        "",
        "[객체별 사용자 상태 응답 수신]",
        "",
        f"원본 이미지: {filename}",
        f"YOLO 탐지 객체 수: {detected_count}",
        f"사용자 응답 객체 수: {user_count}",
        ""
    ]

    for idx in range(detected_count):
        yolo_item = yolo_predictions[idx]
        user_item = user_obj_map[idx]
        class_name = yolo_item.get("class_name", "미분류")
        confidence = float(yolo_item.get("confidence", 0.0)) * 100

        log_lines.extend([
            f"객체 인덱스: {idx}",
            f"폐기물 종류: {class_name}",
            f"AI 신뢰도: {confidence:.1f}%",
            f"오염 여부: {user_item.is_contaminated}",
            f"내용물 잔여 여부: {user_item.has_remaining_contents}",
            ""
        ])

    log_lines.append("전체 객체별 사용자 응답 연결 완료")
    logger.info("\n".join(log_lines))

    # 7. 검출된 폐기물 종류 목록 중복 없이 추출 (순서 보존)
    unique_waste_types = list(dict.fromkeys(
        p.get("class_name") for p in yolo_predictions if p.get("class_name")
    ))
    waste_type_str = ", ".join(unique_waste_types) if unique_waste_types else "기타 폐기물"

    # 8. LLM 호출용 객체 정보 리스트 구성
    objects_info = []
    for idx in range(detected_count):
        yolo_item = yolo_predictions[idx]
        user_item = user_obj_map[idx]
        objects_info.append({
            "prediction_index": idx,
            "waste_type": yolo_item.get("class_name", "미분류"),
            "confidence": float(yolo_item.get("confidence", 0.0)),
            "is_contaminated": user_item.is_contaminated,
            "has_remaining_contents": user_item.has_remaining_contents,
        })

    # 9. Google Gemini LLM API 일괄 호출하여 객체별 가이드 생성
    try:
        llm_guides = await generate_multi_object_guide(
            objects_info=objects_info,
            region=request.region
        )
    except LLMNotConfiguredError as e:
        logger.error(f"LLM 설정 누락 (HTTP 503): {e}")
        raise HTTPException(
            status_code=503,
            detail="서버의 Gemini API 키가 설정되지 않았습니다. .env에 GEMINI_API_KEY를 설정해 주세요."
        )
    except LLMCallError as e:
        logger.error(f"LLM 서비스 호출 실패 (HTTP 502): {e}")
        raise HTTPException(
            status_code=502,
            detail=f"분리배출 가이드 생성 중 AI 서비스 오류가 발생했습니다: {str(e)}"
        )
    except Exception as e:
        logger.error(f"가이드 생성 도중 예상치 못한 오류: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"분리배출 가이드 생성 중 서버 내부 오류가 발생했습니다: {str(e)}"
        )

    # 10. LLM 가이드 결과와 객체 정보 매핑
    guide_map = {g["prediction_index"]: g for g in llm_guides}
    response_objects: List[WasteGuideObjectResponse] = []

    for info in objects_info:
        idx = info["prediction_index"]
        g = guide_map.get(idx, {})
        response_objects.append(
            WasteGuideObjectResponse(
                prediction_index=idx,
                waste_type=info["waste_type"],
                confidence=round(info["confidence"], 4),
                is_contaminated=info["is_contaminated"],
                has_remaining_contents=info["has_remaining_contents"],
                answer=g.get("answer", "")
            )
        )

    # 11. 최종 객체별 분리배출 가이드 응답 반환
    return WasteGuideResponse(
        success=True,
        waste_type=waste_type_str,
        objects=response_objects,
        message=f"총 {len(response_objects)}개 객체에 대한 분리배출 가이드 생성이 완료되었습니다."
    )


# ==========================================
# 5. Android AI 탭 전용 채팅 API (POST /api/chat)
# ==========================================
@router.post("/chat", response_model=WasteChatResponse)
async def chat_with_ai(
    question: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
):
    """
    Android AI 탭 전용 채팅 엔드포인트.
    질문만, 사진만, 질문+사진 모두 허용하며 uploads/ 저장 및 YOLO 추론 없이 Gemini에 직접 질의합니다.
    """
    cleaned_question = question.strip() if question is not None else ""
    image_bytes: Optional[bytes] = None
    image_mime_type: Optional[str] = None

    if image is not None:
        chunks: List[bytes] = []
        total_size = 0
        try:
            while True:
                chunk = await image.read(1024 * 1024)
                if not chunk:
                    break
                total_size += len(chunk)
                if total_size > CHAT_MAX_IMAGE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="업로드 가능한 이미지 크기(10MB)를 초과했습니다."
                    )
                chunks.append(chunk)
        finally:
            await image.close()

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="비어 있는 이미지 파일입니다."
            )

        raw_content_type = (image.content_type or "").split(";")[0].strip().lower()
        extension = Path(image.filename or "").suffix.lower()

        if extension and extension not in CHAT_ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail="지원하지 않는 이미지 형식입니다. JPEG, PNG, WebP 형식만 지원합니다."
            )

        if raw_content_type in CHAT_ALLOWED_MIME_MAP:
            image_mime_type = CHAT_ALLOWED_MIME_MAP[raw_content_type]
        elif raw_content_type in ("", "application/octet-stream") and extension in CHAT_ALLOWED_EXTENSIONS:
            image_mime_type = CHAT_ALLOWED_EXTENSIONS[extension]
        else:
            raise HTTPException(
                status_code=415,
                detail="지원하지 않는 이미지 형식입니다. JPEG, PNG, WebP 형식만 지원합니다."
            )

        image_bytes = b"".join(chunks)

    if not cleaned_question and image_bytes is None:
        raise HTTPException(
            status_code=400,
            detail="질문 또는 사진 중 하나 이상을 입력해 주세요."
        )

    effective_question = (
        cleaned_question if cleaned_question else CHAT_DEFAULT_IMAGE_QUESTION
    )

    try:
        answer = await generate_chat_answer(
            question=effective_question,
            image_bytes=image_bytes,
            image_mime_type=image_mime_type,
        )
    except LLMNotConfiguredError as e:
        logger.error(f"AI 채팅 LLM 설정 누락 (HTTP 503): {e}")
        raise HTTPException(
            status_code=503,
            detail="서버의 Gemini API 키가 설정되지 않았습니다. .env에 GEMINI_API_KEY를 설정해 주세요."
        )
    except LLMCallError as e:
        logger.error(f"AI 채팅 LLM 호출 실패 (HTTP 502): {e}")
        raise HTTPException(
            status_code=502,
            detail="AI 답변 생성 중 서비스 오류가 발생했습니다. 잠시 후 다시 시도해 주세요."
        )
    except Exception as e:
        logger.error(f"AI 채팅 처리 중 예상치 못한 오류: {type(e).__name__}")
        raise HTTPException(
            status_code=502,
            detail="AI 답변 생성 중 오류가 발생했습니다."
        )

    return WasteChatResponse(answer=answer)
