"""
llm_service.py
--------------
Google Gemini API (google-genai SDK)를 활용한 맞춤형 다중 객체 자연어 분리배출 안내문 생성 전담 서비스 모듈입니다.

주요 특징:
1. 최신 공식 Google GenAI Python SDK (`from google import genai`) 사용
2. 사진 내 모든 탐지 객체(N개)를 단일 호출(Single Batched Request)로 일괄 생성하여 처리 속도 및 비용 최적화
3. Pydantic 기반 Structured Output (`response_schema`)을 적용하여 prediction_index 매핑 컨테이너를 유지하되,
   답변 본문(`answer`)은 인위적인 제목/단계 구분 없이 자유롭고 자연스러운 한국어 설명문으로 생성
4. 환경변수 `GEMINI_API_KEY`, `GEMINI_MODEL` (기본값: gemini-3.1-flash-lite) 지원
5. API 키 미설정 시 HTTP 503 매핑 예외(LLMNotConfiguredError) 발생
6. 외부 API 통신/호출 장애 또는 응답 검증 실패 시 HTTP 502 매핑 예외(LLMCallError) 발생
7. API Key 및 민감정보 절대 로깅 방지
8. 할루시네이션(임의 요일/시간/장소) 방지 및 객체별 상태 차이 반영 지침 적용
9. 임의 고정 대체 문구 배제: Gemini가 생성하지 않은 가짜 안내문을 성공 응답으로 위장하지 않고 검증 실패 시 오류 반환
"""

import os
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.genai.errors import APIError

# .env 파일 로드 (프로젝트 루트 기준)
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

logger = logging.getLogger("LLMService")


# ==========================================
# 사용자 정의 예외 클래스
# ==========================================
class LLMNotConfiguredError(Exception):
    """Gemini API 키가 환경변수에 설정되지 않았을 때 발생하는 예외 (HTTP 503 매핑)"""
    pass


class LLMCallError(Exception):
    """외부 Gemini API 호출 실패 또는 파싱/검증 중 오류가 발생했을 때 발생하는 예외 (HTTP 502 매핑)"""
    pass


# ==========================================
# Pydantic 기반 Structured Output 스키마
# ==========================================
class WasteObjectGuideItem(BaseModel):
    """단일 객체에 대한 분리배출 자연어 안내 모델"""
    prediction_index: int = Field(
        ...,
        ge=0,
        description="요청받은 객체의 prediction_index (0 이상의 정수)"
    )
    answer: str = Field(
        ...,
        description="해당 폐기물 객체의 상태(오염 여부, 내용물 잔여 여부, 재질 등)를 종합적으로 반영한 맞춤형 자연어 분리배출 안내문"
    )


class MultiWasteGuideLLMResponse(BaseModel):
    """전체 탐지 객체에 대한 일괄 분리배출 안내 모델 (Gemini Structured Output용)"""
    items: List[WasteObjectGuideItem] = Field(
        ...,
        description="탐지된 모든 객체별 분리배출 자연어 안내 목록"
    )


# ==========================================
# 환경 설정 확인 함수
# ==========================================
def get_llm_config() -> Dict[str, Any]:
    """
    현재 설정된 Gemini API 환경변수를 확인합니다.
    보안을 위해 API 키 값 자체는 외부에 노출하지 않고 존재 여부만 반환합니다.
    """
    # .env 파일 로드 (이미 환경변수가 주입된 경우 우선 유지)
    load_dotenv(BASE_DIR / ".env")
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    model = (os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite").strip()

    return {
        "provider": "gemini",
        "has_key": bool(api_key),
        "model": model
    }


def is_llm_configured() -> bool:
    """Gemini API 키가 설정되어 있는지 확인합니다."""
    return get_llm_config()["has_key"]


# ==========================================
# 프롬프트 구성 함수
# ==========================================
def _build_multi_guide_prompt(
    objects_info: List[Dict[str, Any]],
    region: Optional[str]
) -> str:
    """
    모든 탐지 객체 정보와 사용자 응답, 지역 정보를 결합하여
    단일 일괄 처리용 Gemini 프롬프트를 생성합니다.
    인위적인 제목/단계 구분 없이 자연스러운 한국어 설명문을 유도합니다.
    """
    region_text = region.strip() if region and region.strip() else "전국 공통 분리배출 기준"

    objects_lines = []
    for obj in objects_info:
        idx = obj["prediction_index"]
        waste_type = obj.get("waste_type", "미분류")
        conf_pct = float(obj.get("confidence", 0.0)) * 100
        is_contaminated = obj.get("is_contaminated", False)
        has_remaining = obj.get("has_remaining_contents", False)

        contam_desc = "있음 (오염됨)" if is_contaminated else "없음 (깨끗함)"
        remain_desc = "있음 (남아있음)" if has_remaining else "없음 (모두 비워짐)"

        objects_lines.append(
            f"[객체 {idx}]\n"
            f"폐기물 종류: {waste_type}\n"
            f"AI 신뢰도: {conf_pct:.1f}%\n"
            f"오염 여부: {contam_desc}\n"
            f"내용물 잔여 여부: {remain_desc}"
        )

    objects_desc = "\n\n".join(objects_lines)
    indices_str = ", ".join(str(o["prediction_index"]) for o in objects_info)

    prompt = f"""당신은 대한민국 환경부 및 지자체 공식 분리배출 지침을 완벽하게 숙지한 '분리배출 가이드 AI 전문가'입니다.
한 장의 사진에서 탐지된 아래 {len(objects_info)}개의 폐기물 객체에 대해, 각 객체의 상태(오염 여부, 내용물 잔여 여부)를 종합적으로 고려하여 올바른 분리배출 방법과 주의사항을 사용자에게 이해하기 쉽게 설명해 주세요.

[탐지된 폐기물 객체 목록]
{objects_desc}

[지역 정보]
- 적용 대상 지역: {region_text}

[답변 생성 지침]
1. 반드시 한국어로 답변합니다.
2. 전달받은 모든 객체(prediction_index: {indices_str})에 대해 각각 1개씩 독립적인 맞춤형 답변(answer)을 생성해야 합니다. 누락되는 인덱스가 없어야 합니다.
3. 각 객체의 폐기물 종류와 사용자 상태 정보(오염 여부, 내용물 잔여 여부)를 종합하여 일반적인 분리배출 방법을 사용자 눈높이에 맞게 자연스러운 문장으로 설명합니다.
4. 필요한 경우 준비 과정, 분리 방법, 배출 방법, 주의사항을 문맥에 맞게 자연스럽게 녹여내어 설명하세요.
5. 미리 정해진 제목(guide_title)이나 번호 매기기(steps) 형식을 강제로 사용할 필요가 없으며, 자연스러운 한국어 설명문으로 작성하세요. (가독성을 위한 문단 구분은 허용)
6. "안녕하세요!", "분리배출 안내를 도와드리겠습니다"와 같은 불필요한 인사말이나 서론 없이 실제 분리배출 방법부터 바로 설명합니다.
7. 객체마다 독립적인 맞춤형 답변을 생성합니다.
8. 같은 폐기물 종류라도 오염 여부와 내용물 잔여 여부가 다르면 그 차이를 답변에 확실하게 반영하세요.
   - 오염이 없는 객체에는 불필요한 세척 안내를 반복하지 마세요.
   - 오염이 심해 물로 씻기지 않거나 지워지지 않는 재질(플라스틱, 비닐, 스티로폼, 종이 등)은 재활용이 불가하므로 일반쓰레기(종량제 봉투)로 배출하도록 안내하세요.
   - 내용물이 남아 있다면 먼저 내용물을 비우는 방법을 구체적으로 안내하세요.
9. 입력받지 않은 오염물 종류나 오염 정도를 임의로 추측하지 마세요.
10. 일반 플라스틱과 투명 페트병을 동일한 품목이라고 임의로 단정하지 마세요.
11. 유리병류의 경우 상표 라벨 및 뚜껑 분리를 안내하고, 깨진 유리는 수거원의 안전을 위해 신문지나 박스에 싸서 종량제 봉투 또는 불연성 마대로 배출하도록 안내하세요.
12. 확인되지 않은 지역별 배출 요일, 시간, 장소(예: "매주 화요일 저녁 8시 101동 앞")를 임의로 생성하지 마세요. 지자체별 규정이 다를 수 있는 경우 "해당 지자체의 지정된 분리배출 요일 및 장소를 확인해 주세요"와 같이 안내하세요.
13. 정확하지 않은 내용을 확실한 사실처럼 표현하지 마세요.
14. 응답은 제공된 JSON 스키마(items 배열 내의 prediction_index, answer)를 준수해야 합니다.
"""
    return prompt


# ==========================================
# 다중 객체 분리배출 가이드 생성 메인 함수
# ==========================================
async def generate_multi_object_guide(
    objects_info: List[Dict[str, Any]],
    region: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    YOLO 분석 결과와 사용자의 객체별 응답 데이터를 바탕으로
    Gemini API를 단 1회 호출(Batched Request)하여 각 객체별 자연어 분리배출 가이드를 일괄 생성합니다.

    Args:
        objects_info: 각 탐지 객체의 정보 리스트
            [{"prediction_index": 0, "waste_type": "플라스틱", "confidence": 0.85,
              "is_contaminated": False, "has_remaining_contents": True}, ...]
        region: 지역 정보 (예: "목포시", None)

    Returns:
        각 객체별 자연어 가이드 리스트:
            [{"prediction_index": 0, "answer": "자연어 설명문..."}, ...]

    Raises:
        LLMNotConfiguredError: GEMINI_API_KEY 미설정 시 (HTTP 503 매핑)
        LLMCallError: Gemini API 호출 또는 파싱/검증 오류 시 (HTTP 502 매핑)
    """
    if not objects_info:
        return []

    config = get_llm_config()
    if not config["has_key"]:
        logger.error("Gemini API 호출 실패: 환경변수 GEMINI_API_KEY가 설정되지 않았습니다.")
        raise LLMNotConfiguredError(
            "서버의 Gemini API 키가 설정되지 않았습니다. .env 파일에 GEMINI_API_KEY를 설정해 주세요."
        )

    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    model_name = config["model"]

    prompt = _build_multi_guide_prompt(objects_info, region)

    logger.info(
        f"Google Gemini API 호출 시작 (모델: {model_name}, 요청 객체 수: {len(objects_info)}개)"
    )

    try:
        # 최신 google-genai SDK 클라이언트 초기화
        client = genai.Client(api_key=api_key)

        # 비동기 생성 요청 (Structured Output 적용)
        response = await client.aio.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=MultiWasteGuideLLMResponse,
                temperature=0.2,
            ),
        )

        # 응답 데이터 파싱
        items: List[Any] = []
        if hasattr(response, "parsed") and response.parsed is not None:
            parsed_data = response.parsed
            if isinstance(parsed_data, MultiWasteGuideLLMResponse):
                items = parsed_data.items
            elif isinstance(parsed_data, dict):
                items = parsed_data.get("items", [])
            else:
                items = getattr(parsed_data, "items", [])
        elif hasattr(response, "text") and response.text:
            raw_json = json.loads(response.text)
            items = raw_json.get("items", [])
        else:
            raise LLMCallError("Gemini 응답 내용이 비어 있습니다.")

        # 표준 Dict 리스트로 변환 및 1차 파싱
        result_items: List[Dict[str, Any]] = []
        for item in items:
            if isinstance(item, BaseModel):
                item_dict = item.model_dump()
            elif isinstance(item, dict):
                item_dict = item
            else:
                item_dict = {
                    "prediction_index": getattr(item, "prediction_index", -1),
                    "answer": getattr(item, "answer", "")
                }
            result_items.append(item_dict)

        # 엄격한 응답 검증 (고정 문구 임의 대체 금지)
        expected_indices = {obj["prediction_index"] for obj in objects_info}
        received_indices = set()

        for it in result_items:
            idx = it.get("prediction_index")
            answer = str(it.get("answer", "")).strip()

            if idx is None or idx not in expected_indices:
                raise LLMCallError(
                    f"Gemini 응답에 유효하지 않은 prediction_index({idx})가 포함되어 있습니다."
                )
            if idx in received_indices:
                raise LLMCallError(
                    f"Gemini 응답에 중복된 prediction_index({idx})가 포함되어 있습니다."
                )
            if not answer:
                raise LLMCallError(
                    f"Gemini가 prediction_index={idx} 객체에 대한 답변(answer)을 빈 문자열로 반환했습니다."
                )

            received_indices.add(idx)

        missing_indices = expected_indices - received_indices
        if missing_indices:
            raise LLMCallError(
                f"Gemini 응답에서 요청한 객체 인덱스({sorted(list(missing_indices))})가 누락되었습니다."
            )

        logger.info(f"Gemini API 자연어 가이드 생성 및 검증 완료 (생성된 객체 수: {len(result_items)}개)")
        return result_items

    except APIError as e:
        error_msg = str(e)
        logger.error(f"Gemini API 호출 에러 (APIError): {error_msg}")
        raise LLMCallError(f"Gemini API 호출에 실패했습니다: {error_msg}") from e
    except json.JSONDecodeError as e:
        logger.error(f"Gemini 응답 JSON 파싱 실패: {e}")
        raise LLMCallError("Gemini 응답을 유효한 JSON 형식으로 해석할 수 없습니다.") from e
    except LLMCallError:
        raise
    except Exception as e:
        logger.error(f"Gemini 가이드 생성 중 예외 발생: {type(e).__name__} - {e}")
        raise LLMCallError(f"분리배출 가이드 생성 중 오류가 발생했습니다: {str(e)}") from e


# ==========================================
# AI 채팅 탭 전용 프롬프트 및 비동기 생성 함수
# ==========================================
def _build_chat_prompt(question: str, has_image: bool) -> str:
    """
    Android AI 채팅 탭 전용 프롬프트를 생성합니다.
    Structured Output 없이 자연스러운 한국어 안내 문자열을 유도합니다.
    """
    image_guidance = (
        "- 첨부된 사진과 사용자 질문을 함께 확인하여 답변하세요.\n"
        "- 사진만으로 품목이나 재질(예: 일반 플라스틱 vs 투명 페트병, 코팅 종이 여부, 복합 재질 등)이 확실하지 않으면 "
        "섣불리 단정하지 말고, 재질 표시(분리배출 마크), 오염 상태, 내용물 잔여 여부 등 정확한 판단에 필요한 정보를 추가로 물어보세요.\n"
        if has_image
        else "- 사진 없이 텍스트 질문만 전달되었으므로, 질문 내용에 맞춰 분리배출 방법과 주의사항을 설명하고, 필요시 재질 표시나 오염 여부 확인 사항을 안내하세요.\n"
    )

    return f"""당신은 대한민국 환경부 및 지자체 공식 분리배출 지침을 안내하는 'RecycleGuide AI 도우미'입니다.
사용자의 질문에 대해 이해하기 쉬운 자연스러운 한국어로 답변해 주세요.

[답변 작성 지침]
1. 반드시 한국어로 답변하세요.
2. 불필요한 JSON 형식이나 인사말/서론 없이 바로 핵심 안내를 자연스러운 문장으로 작성하세요.
{image_guidance}3. 오염 여부나 내용물 잔여 여부에 따라 세척, 비우기, 일반쓰레기(종량제 봉투) 배출 여부 등 주의사항을 이해하기 쉽게 설명하세요.
4. 확인되지 않은 특정 지자체의 수거 요일, 배출 시간, 구체적인 배출 장소를 임의로 지어내지 마세요. 지자체마다 기준이 다를 수 있는 경우 거주지 지자체의 배출 기준을 확인하도록 안내하세요.
5. 정확하지 않은 내용을 확실한 사실처럼 단정하지 마세요.

[사용자 질문]
{question}"""


async def generate_chat_answer(
    question: str,
    image_bytes: Optional[bytes] = None,
    image_mime_type: Optional[str] = None,
) -> str:
    """
    AI 채팅 탭 요청(질문 텍스트 및/또는 이미지 바이트)을 바탕으로
    Gemini API를 단 1회 호출하여 한국어 자연어 답변 문자열을 반환합니다.

    Raises:
        LLMNotConfiguredError: GEMINI_API_KEY 미설정 시 (HTTP 503 매핑)
        LLMCallError: Gemini API 호출 실패 또는 빈 응답 시 (HTTP 502 매핑)
    """
    config = get_llm_config()
    if not config["has_key"]:
        logger.error("Gemini 채팅 호출 실패: 환경변수 GEMINI_API_KEY가 설정되지 않았습니다.")
        raise LLMNotConfiguredError(
            "서버의 Gemini API 키가 설정되지 않았습니다. .env 파일에 GEMINI_API_KEY를 설정해 주세요."
        )

    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    model_name = config["model"]
    has_image = image_bytes is not None

    if has_image and not image_mime_type:
        raise LLMCallError("이미지 MIME 타입이 누락되었습니다.")

    prompt = _build_chat_prompt(question=question, has_image=has_image)

    if has_image:
        contents: Any = [
            types.Part.from_bytes(data=image_bytes, mime_type=image_mime_type),
            prompt,
        ]
    else:
        contents = prompt

    logger.info(
        f"Google Gemini 채팅 API 호출 시작 (모델: {model_name}, 이미지 포함: {has_image})"
    )

    try:
        client = genai.Client(api_key=api_key)

        response = await client.aio.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=0.2,
            ),
        )

        answer = (getattr(response, "text", None) or "").strip()
        if not answer:
            logger.error("Gemini 채팅 API가 빈 응답을 반환했습니다.")
            raise LLMCallError("AI가 유효한 답변을 생성하지 못했습니다.")

        logger.info(f"Gemini 채팅 API 답변 생성 완료 (길이: {len(answer)}자)")
        return answer

    except APIError as e:
        logger.error(f"Gemini 채팅 API 호출 에러 (APIError): {type(e).__name__}")
        raise LLMCallError("외부 AI 서비스 호출 중 오류가 발생했습니다.") from e
    except LLMCallError:
        raise
    except Exception as e:
        logger.error(f"Gemini 채팅 답변 생성 중 예외 발생: {type(e).__name__}")
        raise LLMCallError("AI 답변 생성 중 오류가 발생했습니다.") from e
