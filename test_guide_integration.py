"""
test_guide_integration.py
-------------------------
FastAPI /api/guide 및 Gemini LLM 자연어 연동 종합 테스트 스크립트

검증 항목:
1. GEMINI_API_KEY 미설정 시 HTTP 503 처리 검증
2. 유효성 검증 (422 유효하지 않은 데이터, 400 객체 수 불일치, 중복 인덱스, 404 미존재 파일)
3. Mock 기반 자연어(answer) 다중 객체 응답 및 prediction_index 1:1 매핑 검증
4. 오류 처리 (응답 누락, 중복 인덱스, 빈 answer, API 에러) 시 고정 문구 대체 없이 502/에러 처리 검증
5. 상태 차이 반영 및 서로 다른 재질 테스트 (단일 객체, 동일 재질 다른 상태, 복합 재질)
6. 실제 Gemini API 호출 검증 (환경변수 키 존재 시 실제 호출)
"""

import asyncio
import os
import json
from pathlib import Path
import unittest
from unittest.mock import patch, MagicMock
from httpx import AsyncClient, ASGITransport
from main import app
from llm_service import (
    WasteObjectGuideItem,
    MultiWasteGuideLLMResponse,
    generate_multi_object_guide,
    LLMCallError,
    is_llm_configured
)


class TestWasteGuideLLMIntegration(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self):
        self.transport = ASGITransport(app=app)
        upload_dir = Path("uploads")
        valid_samples = [
            f.name for f in upload_dir.glob("waste_*.jpg")
            if (upload_dir / f"{f.stem}.json").is_file() and not f.name.endswith("_annotated.jpg")
        ]
        if not valid_samples:
            raise FileNotFoundError("uploads 디렉터리에 유효한 샘플 파일(.jpg 및 .json)이 없습니다.")

        self.sample_filename = valid_samples[0]
        json_path = upload_dir / f"{Path(self.sample_filename).stem}.json"
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.detected_count = len(data.get("predictions", []))

    async def test_01_missing_gemini_key_returns_503(self):
        """API 키가 없을 때 503 Service Unavailable 및 안내 문구 반환 확인"""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}, clear=False):
            async with AsyncClient(transport=self.transport, base_url="http://test") as ac:
                payload = {
                    "filename": self.sample_filename,
                    "objects": [
                        {"prediction_index": i, "is_contaminated": False, "has_remaining_contents": False}
                        for i in range(self.detected_count)
                    ],
                    "region": "목포시"
                }
                response = await ac.post("/api/guide", json=payload)
                self.assertEqual(response.status_code, 503)
                data = response.json()
                self.assertIn("GEMINI_API_KEY", data.get("detail", ""))

    async def test_02_validation_errors(self):
        """기본 입력값 유효성 검사 (400, 404, 422) 동작 확인"""
        async with AsyncClient(transport=self.transport, base_url="http://test") as ac:
            # 1. 존재하지 않는 파일명 -> 404
            res = await ac.post("/api/guide", json={
                "filename": "non_existent_waste_9999.jpg",
                "objects": [{"prediction_index": 0, "is_contaminated": False, "has_remaining_contents": False}]
            })
            self.assertEqual(res.status_code, 404)

            # 2. 객체 수 불일치 -> 400
            mismatched_count = self.detected_count + 1
            res = await ac.post("/api/guide", json={
                "filename": self.sample_filename,
                "objects": [
                    {"prediction_index": i, "is_contaminated": False, "has_remaining_contents": False}
                    for i in range(mismatched_count)
                ]
            })
            self.assertEqual(res.status_code, 400)
            self.assertIn("객체 수", res.json().get("detail", ""))

            # 3. 중복된 prediction_index -> 400
            dup_objects = [
                {"prediction_index": 0, "is_contaminated": False, "has_remaining_contents": False}
                for _ in range(self.detected_count)
            ]
            res = await ac.post("/api/guide", json={
                "filename": self.sample_filename,
                "objects": dup_objects
            })
            self.assertEqual(res.status_code, 400)
            self.assertIn("중복된", res.json().get("detail", ""))

            # 4. 범위를 벗어난 prediction_index -> 400
            invalid_objects = [
                {"prediction_index": i, "is_contaminated": False, "has_remaining_contents": False}
                for i in range(self.detected_count - 1)
            ] + [{"prediction_index": 999, "is_contaminated": False, "has_remaining_contents": False}]
            res = await ac.post("/api/guide", json={
                "filename": self.sample_filename,
                "objects": invalid_objects
            })
            self.assertEqual(res.status_code, 400)
            self.assertIn("존재하지 않는", res.json().get("detail", ""))

            # 5. 경로 조작 시도 (Path traversal) -> 400
            res = await ac.post("/api/guide", json={
                "filename": "../etc/passwd",
                "objects": []
            })
            self.assertEqual(res.status_code, 400)

    async def test_03_successful_natural_guide_mock(self):
        """Mock을 통해 변경된 자연어 answer 스키마 및 N개 객체 1:1 매핑 검증"""
        mock_items = [
            WasteObjectGuideItem(
                prediction_index=i,
                answer=f"객체 {i}번에 대한 Gemini 자연어 분리배출 안내문입니다. 깨끗이 비우고 전용함에 배출하세요."
            )
            for i in range(self.detected_count)
        ]

        mock_llm_response = MultiWasteGuideLLMResponse(items=mock_items)

        with patch.dict(os.environ, {"GEMINI_API_KEY": "dummy_test_key"}):
            with patch("google.genai.Client") as mock_client_cls:
                mock_client = MagicMock()
                mock_client_cls.return_value = mock_client

                mock_generate_result = MagicMock()
                mock_generate_result.parsed = mock_llm_response
                mock_generate_result.text = mock_llm_response.model_dump_json()

                mock_client.aio.models.generate_content.return_value = asyncio.Future()
                mock_client.aio.models.generate_content.return_value.set_result(mock_generate_result)

                async with AsyncClient(transport=self.transport, base_url="http://test") as ac:
                    payload = {
                        "filename": self.sample_filename,
                        "objects": [
                            {"prediction_index": i, "is_contaminated": False, "has_remaining_contents": False}
                            for i in range(self.detected_count)
                        ],
                        "region": "목포시"
                    }
                    response = await ac.post("/api/guide", json=payload)
                    self.assertEqual(response.status_code, 200)

                    data = response.json()
                    self.assertTrue(data["success"])
                    self.assertIn("objects", data)
                    self.assertEqual(len(data["objects"]), self.detected_count)

                    for i in range(self.detected_count):
                        obj = data["objects"][i]
                        self.assertEqual(obj["prediction_index"], i)
                        self.assertIn("answer", obj)
                        self.assertIsInstance(obj["answer"], str)
                        self.assertGreater(len(obj["answer"]), 10)
                        # 이전 필드 제거 확인
                        self.assertNotIn("guide_title", obj)
                        self.assertNotIn("steps", obj)
                        self.assertNotIn("cautions", obj)

                    # 최상위 호환 필드 제거 확인
                    self.assertNotIn("guide_title", data)
                    self.assertNotIn("steps", data)
                    self.assertNotIn("cautions", data)

    async def test_04_llm_error_and_validation_handling(self):
        """Gemini 응답 누락, 빈 answer, 중복 인덱스 시 고정 문구 대체 없이 502/예외 처리 확인"""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "dummy_test_key"}):
            # 1. 특정 prediction_index가 누락된 경우
            with patch("google.genai.Client") as mock_client_cls:
                mock_client = MagicMock()
                mock_client_cls.return_value = mock_client

                partial_response = MultiWasteGuideLLMResponse(items=[
                    WasteObjectGuideItem(prediction_index=0, answer="0번 답변")
                ])
                res_mock = MagicMock()
                res_mock.parsed = partial_response
                res_mock.text = partial_response.model_dump_json()

                mock_client.aio.models.generate_content.return_value = asyncio.Future()
                mock_client.aio.models.generate_content.return_value.set_result(res_mock)

                with self.assertRaises(LLMCallError) as cm:
                    await generate_multi_object_guide([
                        {"prediction_index": 0, "waste_type": "캔", "confidence": 0.9, "is_contaminated": False, "has_remaining_contents": False},
                        {"prediction_index": 1, "waste_type": "유리", "confidence": 0.8, "is_contaminated": False, "has_remaining_contents": False}
                    ])
                self.assertIn("누락", str(cm.exception))

            # 2. answer가 빈 문자열인 경우
            with patch("google.genai.Client") as mock_client_cls:
                mock_client = MagicMock()
                mock_client_cls.return_value = mock_client

                empty_answer_response = MultiWasteGuideLLMResponse(items=[
                    WasteObjectGuideItem(prediction_index=0, answer="   ")
                ])
                res_mock = MagicMock()
                res_mock.parsed = empty_answer_response
                res_mock.text = empty_answer_response.model_dump_json()

                mock_client.aio.models.generate_content.return_value = asyncio.Future()
                mock_client.aio.models.generate_content.return_value.set_result(res_mock)

                with self.assertRaises(LLMCallError) as cm:
                    await generate_multi_object_guide([
                        {"prediction_index": 0, "waste_type": "캔", "confidence": 0.9, "is_contaminated": False, "has_remaining_contents": False}
                    ])
                self.assertIn("빈 문자열", str(cm.exception))

            # 3. 중복된 prediction_index를 반환한 경우
            with patch("google.genai.Client") as mock_client_cls:
                mock_client = MagicMock()
                mock_client_cls.return_value = mock_client

                duplicate_response = MultiWasteGuideLLMResponse(items=[
                    WasteObjectGuideItem(prediction_index=0, answer="답변 A"),
                    WasteObjectGuideItem(prediction_index=0, answer="답변 B")
                ])
                res_mock = MagicMock()
                res_mock.parsed = duplicate_response
                res_mock.text = duplicate_response.model_dump_json()

                mock_client.aio.models.generate_content.return_value = asyncio.Future()
                mock_client.aio.models.generate_content.return_value.set_result(res_mock)

                with self.assertRaises(LLMCallError) as cm:
                    await generate_multi_object_guide([
                        {"prediction_index": 0, "waste_type": "캔", "confidence": 0.9, "is_contaminated": False, "has_remaining_contents": False}
                    ])
                self.assertIn("중복된", str(cm.exception))

    async def test_05_real_gemini_api_call_scenarios(self):
        """실제 Google Gemini API 호출: 단일 객체, 동일 재질 다른 상태, 복합 재질 검증"""
        if not is_llm_configured():
            self.skipTest("실제 GEMINI_API_KEY가 설정되지 않아 실제 API 테스트를 건너뜁니다.")

        # 테스트 케이스 1 & 2 & 3:
        # 객체 0: 캔 (오염 없음, 내용물 없음) -> 단일 객체 깨끗한 캔 배출
        # 객체 1: 플라스틱 (오염 없음, 내용물 없음) -> 깨끗한 플라스틱 배출
        # 객체 2: 플라스틱 (오염 있음, 내용물 있음) -> 오염 및 잔여물 처리 배출
        test_objects = [
            {
                "prediction_index": 0,
                "waste_type": "캔",
                "confidence": 0.918,
                "is_contaminated": False,
                "has_remaining_contents": False
            },
            {
                "prediction_index": 1,
                "waste_type": "플라스틱",
                "confidence": 0.852,
                "is_contaminated": False,
                "has_remaining_contents": False
            },
            {
                "prediction_index": 2,
                "waste_type": "플라스틱",
                "confidence": 0.791,
                "is_contaminated": True,
                "has_remaining_contents": True
            }
        ]

        results = None
        for attempt in range(3):
            try:
                results = await generate_multi_object_guide(test_objects, region="목포시")
                break
            except LLMCallError as e:
                if "503" in str(e) or "UNAVAILABLE" in str(e):
                    if attempt < 2:
                        await asyncio.sleep(2.0)
                        continue
                raise

        self.assertIsNotNone(results)
        self.assertEqual(len(results), 3)

        for i, res in enumerate(results):
            self.assertEqual(res["prediction_index"], i)
            self.assertIn("answer", res)
            self.assertIsInstance(res["answer"], str)
            self.assertGreater(len(res["answer"].strip()), 15)

        can_answer = results[0]["answer"]
        clean_plastic_answer = results[1]["answer"]
        dirty_plastic_answer = results[2]["answer"]

        # 상태 차이 반영 확인
        self.assertNotEqual(clean_plastic_answer, dirty_plastic_answer)

        # 실제 전체 엔드포인트(/api/guide) 호출도 성공하는지 확인
        async with AsyncClient(transport=self.transport, base_url="http://test") as ac:
            payload = {
                "filename": self.sample_filename,
                "objects": [
                    {"prediction_index": i, "is_contaminated": False, "has_remaining_contents": False}
                    for i in range(self.detected_count)
                ],
                "region": "목포시"
            }
            res = None
            for attempt in range(3):
                res = await ac.post("/api/guide", json=payload)
                if res.status_code == 502 and ("503" in res.text or "UNAVAILABLE" in res.text):
                    if attempt < 2:
                        await asyncio.sleep(2.0)
                        continue
                break

            self.assertIsNotNone(res)
            self.assertEqual(res.status_code, 200)
            res_data = res.json()
            self.assertTrue(res_data["success"])
            self.assertEqual(len(res_data["objects"]), self.detected_count)


if __name__ == "__main__":
    unittest.main()
