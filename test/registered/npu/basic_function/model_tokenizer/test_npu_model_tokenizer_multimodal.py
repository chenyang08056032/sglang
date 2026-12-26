import json
import os
import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.test_ascend_utils import QWEN3_VL_8B_INSTRUCT_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=1200, suite="full-test-1-npu-a3", nightly=True)

# A 1x1 PNG used to verify image acceptance / rejection of the VLM.
_TINY_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGA"
    "hKmMIQAAAABJRU5ErkJggg=="
)


def _image_chat_payload(model: str) -> dict:
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{_TINY_PNG_BASE64}"
                        },
                    },
                    {"type": "text", "text": "What is in this image?"},
                ],
            }
        ],
        "max_tokens": 16,
        "temperature": 0,
    }


class TestNpuModelTokenizerMultimodal(CustomTestCase):
    """The combination of model and tokenizer parameters was tested, and the streaming request inference was successful.

    [Test Category] Functional
    [Test Target] model & tokenizer on NPU
    --enable-multimodal; --revision; --model-impl
    """

    @classmethod
    def setUpClass(cls):
        cls.model = QWEN3_VL_8B_INSTRUCT_WEIGHTS_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        other_args = [
            "--trust-remote-code",
            "--mem-fraction-static",
            "0.8",
            "--attention-backend",
            "ascend",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
            "--enable-multimodal",
            "--revision",
            "1.0.0",
            "--model-impl",
            "sglang",
        ]
        cls.out_log_file = open("./cache_out_log.txt", "w+", encoding="utf-8")
        cls.err_log_file = open("./cache_err_log.txt", "w+", encoding="utf-8")

        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
            return_stdout_stderr=(cls.out_log_file, cls.err_log_file),
        )

    @classmethod
    def tearDownClass(cls):
        """Clean up after the test class by killing the server process and removing generated directories."""
        kill_process_tree(cls.process.pid)
        for fh in (cls.out_log_file, cls.err_log_file):
            try:
                fh.close()
            except OSError:
                pass
        for path in ("./cache_out_log.txt", "./cache_err_log.txt"):
            try:
                os.remove(path)
            except OSError:
                pass

    def test_revision_server_info(self):
        # The revision value was verified to be 1.0.0.
        response = requests.get(f"{DEFAULT_URL_FOR_TEST}/server_info")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["revision"], "1.0.0")

    def test_model_tokenizer_stream_request(self):
        text1 = "The capital of France is"
        response = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/generate",
            json={
                "text": text1,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 64,
                },
                "stream": True,
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("Paris", response.text)
        has_text = False
        # Stream With Reasoning
        for line in response.iter_lines():
            if line:
                line = line.decode("utf-8")
                if line.startswith("data:") and not line.startswith("data: [DONE]"):
                    data = json.loads(line[6:])
                    if "text" in data and len(data["text"]) > 0:
                        has_text = True
        self.assertTrue(
            has_text,
            "The text is a stream response",
        )

        self.err_log_file.seek(0)
        content = self.err_log_file.read()
        # The `--model-impl` configuration specifies assertions for sglang parameters.
        self.assertIn("type=Qwen3VLForConditionalGeneration", content)
        # Assertions for the --enable-multimodal parameter
        self.assertIn("Using ascend_attn as multimodal attention backend", content)


class TestDisableMultimodal(CustomTestCase):
    """Testcase: Verify --disable-multimodal serves a multimodal model as text-only
    and rejects image requests, while the default server accepts them.

    [Test Category] Parameter
    [Test Target] --disable-multimodal
    """

    @classmethod
    def setUpClass(cls):
        cls.model = QWEN3_VL_8B_INSTRUCT_WEIGHTS_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        base_args = [
            "--trust-remote-code",
            "--mem-fraction-static",
            "0.8",
            "--attention-backend",
            "ascend",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
        ]
        # 1) Default server: the same image request is accepted.
        default_process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=base_args,
        )
        try:
            cls.default_image_response = requests.post(
                f"{cls.base_url}/v1/chat/completions",
                json=_image_chat_payload(cls.model),
                timeout=240,
            )
        finally:
            terminate_and_kill_process_tree(default_process)

        # 2) Server with --disable-multimodal: serves the VLM as text-only.
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[*base_args, "--disable-multimodal"],
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_default_image_request_succeeds(self):
        self.assertEqual(
            self.default_image_response.status_code,
            200,
            self.default_image_response.text,
        )
        content = self.default_image_response.json()["choices"][0]["message"][
            "content"
        ]
        self.assertTrue(
            content,
            f"empty image response: {self.default_image_response.text}",
        )

    def test_text_only_request_succeeds(self):
        response = requests.post(
            f"{self.base_url}/generate",
            json={
                "text": "The capital of France is",
                "sampling_params": {"temperature": 0, "max_new_tokens": 64},
            },
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertIn("Paris", data.get("text", ""))

    def test_text_only_chat_completion_succeeds(self):
        """Text-only /v1/chat/completions still works on the same endpoint that
        rejects images."""
        response = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "model": self.model,
                "messages": [
                    {"role": "user", "content": "The capital of France is"}
                ],
                "max_tokens": 64,
                "temperature": 0,
            },
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)
        content = response.json()["choices"][0]["message"]["content"]
        self.assertIn("Paris", content)

    def test_image_request_rejected(self):
        response = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=_image_chat_payload(self.model),
            timeout=120,
        )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("Model only supports text input", response.text)
        self.assertIn("image_url", response.text)

        # The server must remain healthy after rejecting the image request.
        health = requests.get(f"{self.base_url}/health", timeout=10)
        self.assertEqual(health.status_code, 200)


if __name__ == "__main__":
    unittest.main()
