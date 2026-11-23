"""
llm_service.py
--------------
LLM(대형 언어 모델)을 활용한 맞춤형 분리배출 안내문 생성 전담 서비스 모듈입니다.

특징:
1. 환경변수(API 키)를 통한 안전한 공급자 관리
2. Google Gemini / OpenAI 등 표준 LLM REST API 호출 지원 (httpx 기반, 별도 무거운 SDK 불필요)
3. API 키 미설정 시 명확한 503 처리 예외(LLMNotConfiguredError) 발생
4. 외부 API 통신 장애 시 502 처리 예외(LLMCallError) 발생
5. API 키 등 민감정보 로깅 방지
"""

import os
import json
import logging
from typing import Any, Dict, List, Optional
import httpx
from dotenv import load_dotenv

# .env 파일이 존재하는 경우 환경변수 로드
load_dotenv()

logger = logging.getLogger("LLMService")


class LLMNotConfiguredError(Exception):
    """LLM API 키 또는 공급자 설정이 누락되었을 때 발생하는 예외 (HTTP 503 매핑)"""
    pass


class LLMCallError(Exception):
    """외부 LLM API 호출 또는 파싱 중 오류가 발생했을 때 발생하는 예외 (HTTP 502 매핑)"""
    pass


def get_llm_config() -> Dict[str, Optional[str]]:
    """
    현재 설정된 LLM 환경변수를 확인합니다.
    API 키 값 자체는 보안을 위해 마스킹하여 반환하거나 존재 여부만 체크합니다.
    """
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if gemini_key:
        return {"provider": "gemini", "has_key": True, "model": os.getenv("GEMINI_MODEL", "gemini-1.5-flash")}
    elif openai_key:
        return {"provider": "openai", "has_key": True, "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini")}
    else:
        return {"provider": None, "has_key": False, "model": None}


def is_llm_configured() -> bool:
    """LLM API 키가 환경변수에 설정되어 있는지 확인합니다."""
    config = get_llm_config()
    return config["has_key"]


def _build_guide_prompt(
    waste_type: str,
    confidence: float,
    total_count: int,
    is_contaminated: bool,
    has_remaining_contents: bool,
    region: Optional[str]
) -> str:
    """
    YOLO 분석 데이터, 사용자 응답, 지역 정보를 결합하여 LLM 프롬프트를 생성합니다.
    """
    region_text = region.strip() if region and region.strip() else "전국 공통 분리배출 기준"
    contaminated_text = "음식물/이물질 묻어 있음 (오염됨)" if is_contaminated else "이물질 없이 깨끗함"
    remaining_text = "내용물이 남아 있음 (비워지지 않음)" if has_remaining_contents else "내용물이 모두 비워짐"

    prompt = f"""당신은 대한민국 환경부 및 지자체 공식 분리배출 지침을 완벽하게 숙지한 '분리배출 가이드 AI 전문가'입니다.
다음 전달받은 폐기물 정보와 사용자 확인 상태를 바탕으로 실생활에서 바로 적용할 수 있는 구체적이고 정확한 맞춤형 분리배출 가이드를 작성하세요.

[입력 데이터]
1. AI 분석 정보
   - 폐기물 종류: {waste_type}
   - 탐지 신뢰도: {confidence * 100:.1f}%
   - 탐지 객체 개수: {total_count}개
2. 사용자 추가 응답
   - 이물질/음식물 오염 여부: {contaminated_text}
   - 내용물 잔여 여부: {remaining_text}
3. 지역 정보
   - 대상 행정구역: {region_text}

[작성 및 출력 지침]
- 반드시 유효한 JSON 형식 하나만 출력해야 합니다.
- 임의의 마크다운(```json) 블록이나 서두/결미 인사말을 붙이지 마세요.
- 오염 여부(is_contaminated)와 내용물 여부(has_remaining_contents)에 따라 세척, 비우기, 종량제 봉투 배출 여부 등 주의사항을 명확히 제시하세요. (예: 음식물이 묻어 씻기지 않는 플라스틱/비닐은 종량제 봉투 배출)
- 출력할 JSON 필드 구조:
{{
  "guide_title": "{waste_type} 분리배출 방법 ({region_text})",
  "steps": [
    "단계별 1단계...",
    "단계별 2단계...",
    "단계별 3단계..."
  ],
  "cautions": [
    "주의사항 1...",
    "주의사항 2..."
  ]
}}
"""
    return prompt


async def generate_disposal_guide(
    waste_type: str,
    confidence: float,
    total_count: int,
    is_contaminated: bool,
    has_remaining_contents: bool,
    region: Optional[str] = None
) -> Dict[str, Any]:
    """
    YOLO 분석 결과와 사용자 응답을 기반으로 LLM을 호출하여 분리배출 가이드를 생성합니다.

    Raises:
        LLMNotConfiguredError: API 키 미설정 시 (HTTP 503 매핑)
        LLMCallError: 외부 API 호출 실패 또는 응답 파싱 실패 시 (HTTP 502 매핑)
    """
    config = get_llm_config()
    provider = config.get("provider")

    if not provider:
        raise LLMNotConfiguredError(
            "LLM API 공급자 및 인증키(API Key)가 설정되지 않았습니다. "
            "서버 환경변수에 GEMINI_API_KEY 또는 OPENAI_API_KEY를 등록해야 합니다."
        )

    prompt = _build_guide_prompt(
        waste_type=waste_type,
        confidence=confidence,
        total_count=total_count,
        is_contaminated=is_contaminated,
        has_remaining_contents=has_remaining_contents,
        region=region
    )

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            if provider == "gemini":
                api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
                model = config["model"] or "gemini-1.5-flash"
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"

                payload = {
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "response_mime_type": "application/json",
                        "temperature": 0.2
                    }
                }

                logger.info(f"Gemini API 호출 시작 (모델: {model})")
                response = await client.post(url, json=payload)

                if response.status_code != 200:
                    logger.error(f"Gemini API 에러 응답 코드: {response.status_code}")
                    raise LLMCallError(f"Gemini API 호출 실패 (HTTP {response.status_code})")

                data = response.json()
                raw_text = data["candidates"][0]["content"]["parts"][0]["text"]

            elif provider == "openai":
                api_key = os.getenv("OPENAI_API_KEY")
                model = config["model"] or "gpt-4o-mini"
                url = "https://api.openai.com/v1/chat/completions"

                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                }
                payload = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "You are an expert waste disposal assistant in Korea. Always output pure valid JSON."},
                        {"role": "user", "content": prompt}
                    ],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.2
                }

                logger.info(f"OpenAI API 호출 시작 (모델: {model})")
                response = await client.post(url, json=payload, headers=headers)

                if response.status_code != 200:
                    logger.error(f"OpenAI API 에러 응답 코드: {response.status_code}")
                    raise LLMCallError(f"OpenAI API 호출 실패 (HTTP {response.status_code})")

                data = response.json()
                raw_text = data["choices"][0]["message"]["content"]

            else:
                raise LLMNotConfiguredError(f"지원하지 않는 LLM 공급자: {provider}")

        # JSON 응답 파싱 및 검증
        parsed = json.loads(raw_text)

        guide_title = parsed.get("guide_title") or f"{waste_type} 분리배출 방법"
        steps = parsed.get("steps") if isinstance(parsed.get("steps"), list) else [str(parsed.get("steps", ""))]
        cautions = parsed.get("cautions") if isinstance(parsed.get("cautions"), list) else [str(parsed.get("cautions", ""))]

        return {
            "guide_title": guide_title,
            "steps": steps,
            "cautions": cautions
        }

    except json.JSONDecodeError as e:
        logger.error(f"LLM 응답 JSON 파싱 실패: {e}")
        raise LLMCallError("LLM 응답을 JSON 형식으로 해석할 수 없습니다.") from e
    except httpx.RequestError as e:
        logger.error(f"외부 LLM 네트워크 통신 실패: {type(e).__name__}")
        raise LLMCallError(f"외부 LLM 서비스 연결 실패: {type(e).__name__}") from e
    except LLMCallError:
        raise
    except Exception as e:
        logger.error(f"LLM 가이드 생성 중 예상치 못한 오류: {e}")
        raise LLMCallError(f"LLM 가이드 생성 실패: {str(e)}") from e
