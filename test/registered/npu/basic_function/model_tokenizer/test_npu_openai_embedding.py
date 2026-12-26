import json
import math
import unittest

import openai

from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.test_ascend_utils import GTE_QWEN2_1_5B_INSTRUCT_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=600, suite="full-test-1-npu-a3", nightly=True)

# Absolute tolerance for fp16 NPU kernels: unit-norm vectors give |norm - 1| ~ 1e-3.
NORM_ATOL = 5e-3
# Tolerance for comparing a renormalized raw vector with the normalized one.
COSINE_ATOL = 2e-3
PROMPTS = [
    "What is the capital of China?",
    "Explain the theory of relativity in one sentence.",
    "SGLang is a fast serving framework for large language models and "
    "vision language models.",
]


def _l2_norm(embedding) -> float:
    return math.sqrt(sum(v * v for v in embedding))


class TestOpenAIEmbedding(CustomTestCase):
    """
    Testcase：Verify the correctness of the embeddings function of gte_Qwen2-1.5B-instruct
    when client.embeddings.create API of openai is called for different inputs

    [Test Category] Parameter
    [Test Target] --is-embedding
    """

    @classmethod
    def setUpClass(cls):
        cls.model = GTE_QWEN2_1_5B_INSTRUCT_WEIGHTS_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.api_key = "sk-123456"

        # Configure embedding-specific args
        other_args = [
            "--is-embedding",
            "--enable-metrics",
            "--attention-backend",
            "ascend",
        ]
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            api_key=cls.api_key,
            other_args=other_args,
        )
        cls.base_url += "/v1"

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_embedding_single(self):
        """Test single embedding request"""
        client = openai.Client(api_key=self.api_key, base_url=self.base_url)
        response = client.embeddings.create(model=self.model, input="Hello world")
        self.assertEqual(len(response.data), 1)
        self.assertTrue(len(response.data[0].embedding) > 0)

    def test_embedding_batch(self):
        """Test batch embedding request"""
        client = openai.Client(api_key=self.api_key, base_url=self.base_url)
        response = client.embeddings.create(
            model=self.model, input=["Hello world", "Test text"]
        )
        self.assertEqual(len(response.data), 2)
        self.assertTrue(len(response.data[0].embedding) > 0)
        self.assertTrue(len(response.data[1].embedding) > 0)

    def test_embedding_single_batch_str(self):
        """Test embedding with a List[str] and length equals to 1"""
        client = openai.Client(api_key=self.api_key, base_url=self.base_url)
        response = client.embeddings.create(model=self.model, input=["Hello world"])
        self.assertEqual(len(response.data), 1)
        self.assertTrue(len(response.data[0].embedding) > 0)

    def test_embedding_single_int_list(self):
        """Test embedding with a List[int] or List[List[int]]]"""
        client = openai.Client(api_key=self.api_key, base_url=self.base_url)
        response = client.embeddings.create(
            model=self.model,
            input=[[15339, 314, 703, 284, 612, 262, 10658, 10188, 286, 2061]],
        )
        self.assertEqual(len(response.data), 1)
        self.assertTrue(len(response.data[0].embedding) > 0)

        response = client.embeddings.create(
            model=self.model,
            input=[15339, 314, 703, 284, 612, 262, 10658, 10188, 286, 2061],
        )
        self.assertEqual(len(response.data), 1)
        self.assertTrue(len(response.data[0].embedding) > 0)

    def test_empty_string_embedding(self):
        """Test embedding an empty string."""

        client = openai.Client(api_key=self.api_key, base_url=self.base_url)

        # Text embedding example with empty string
        text = ""
        # Expect a BadRequestError for empty input
        with self.assertRaises(openai.BadRequestError) as cm:
            client.embeddings.create(
                model=self.model,
                input=text,
            )
        # check the status code
        self.assertEqual(cm.exception.status_code, 400)

    def test_embedding_with_dimensions_parameter(self):
        """Test that non-Matryoshka models reject dimensions parameter."""
        client = openai.Client(api_key=self.api_key, base_url=self.base_url)

        # Test that specifying dimensions fails for non-Matryoshka models
        with self.assertRaises(openai.BadRequestError) as cm:
            client.embeddings.create(
                model=self.model, input="Hello world", dimensions=512
            )

        self.assertEqual(cm.exception.status_code, 400)


class TestMatryoshkaEmbeddingModel(CustomTestCase):
    """Test class for Model that supports Matryoshka embedding functionality, using OpenAI API."""

    @classmethod
    def setUpClass(cls):
        cls.model = GTE_QWEN2_1_5B_INSTRUCT_WEIGHTS_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.api_key = "sk-123456"
        cls.matryoshka_dims = [128, 256, 512, 768, 1024]

        # Configure embedding-specific args with Matryoshka support via json_model_override_args
        matryoshka_config = {
            "is_matryoshka": True,
            "matryoshka_dimensions": cls.matryoshka_dims,
        }
        other_args = [
            "--is-embedding",
            "--enable-metrics",
            "--json-model-override-args",
            json.dumps(matryoshka_config),
            "--attention-backend",
            "ascend",
        ]
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            api_key=cls.api_key,
            other_args=other_args,
        )
        cls.base_url += "/v1"

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process"):
            kill_process_tree(cls.process.pid)

    def test_matryoshka_embedding_valid_dimensions(self):
        """Test Matryoshka embedding with valid dimensions."""
        client = openai.Client(api_key=self.api_key, base_url=self.base_url)

        # Test with various valid dimensions
        for dimensions in self.matryoshka_dims:
            with self.subTest(dimensions=dimensions):
                response = client.embeddings.create(
                    model=self.model, input="Hello world", dimensions=dimensions
                )
                self.assertEqual(len(response.data), 1)
                self.assertEqual(len(response.data[0].embedding), dimensions)

    def test_matryoshka_embedding_batch_same_dimensions(self):
        """Test Matryoshka embedding with batch input and same dimensions."""
        client = openai.Client(api_key=self.api_key, base_url=self.base_url)

        response = client.embeddings.create(
            model=self.model,
            input=["Hello world", "Test text", "Another example"],
            dimensions=256,
        )

        self.assertEqual(len(response.data), 3)
        for embedding_data in response.data:
            self.assertEqual(len(embedding_data.embedding), 256)

    def test_matryoshka_embedding_no_dimensions(self):
        """Test embedding without specifying dimensions (should use full size)."""
        client = openai.Client(api_key=self.api_key, base_url=self.base_url)

        response = client.embeddings.create(model=self.model, input="Hello world")

        self.assertEqual(len(response.data), 1)

        # Should return full embedding size when no dimensions specified
        self.assertEqual(len(response.data[0].embedding), 1536)

    def test_matryoshka_embedding_invalid_dimensions(self):
        """Test Matryoshka embedding with invalid dimensions."""
        client = openai.Client(api_key=self.api_key, base_url=self.base_url)

        for dimensions in [100, 0, -1, 10000]:
            with self.assertRaises(openai.BadRequestError) as cm:
                client.embeddings.create(
                    model=self.model,
                    input="Hello world",
                    dimensions=dimensions,
                )
            self.assertEqual(cm.exception.status_code, 400)


class TestDisableNormalizeEmbedding(CustomTestCase):
    """Testcase: Verify --disable-normalize-embedding returns the raw pooled vector
    instead of the L2-normalized one, and only rescales (direction unchanged).

    [Test Category] Parameter
    [Test Target] --disable-normalize-embedding
    """

    @classmethod
    def setUpClass(cls):
        cls.model = GTE_QWEN2_1_5B_INSTRUCT_WEIGHTS_PATH
        cls.root_url = DEFAULT_URL_FOR_TEST
        cls.base_url = DEFAULT_URL_FOR_TEST + "/v1"
        cls.api_key = "sk-123456"
        base_args = [
            "--is-embedding",
            "--enable-metrics",
            "--attention-backend",
            "ascend",
        ]
        # Two servers with the same model: default normalization, then the flag.
        cls.emb_default = cls._request_embeddings(base_args)
        cls.emb_disabled = cls._request_embeddings(
            [*base_args, "--disable-normalize-embedding"]
        )

    @classmethod
    def _request_embeddings(cls, other_args):
        process = popen_launch_server(
            cls.model,
            cls.root_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            api_key=cls.api_key,
            other_args=other_args,
        )
        try:
            client = openai.Client(api_key=cls.api_key, base_url=cls.base_url)
            response = client.embeddings.create(
                model=cls.model, input=PROMPTS, encoding_format="float"
            )
            data = sorted(response.data, key=lambda item: item.index)
            return [list(item.embedding) for item in data]
        finally:
            terminate_and_kill_process_tree(process)

    def test_default_output_is_l2_normalized(self):
        self.assertEqual(len(self.emb_default), len(PROMPTS))
        for prompt, embedding in zip(PROMPTS, self.emb_default):
            norm = _l2_norm(embedding)
            self.assertAlmostEqual(
                norm, 1.0, delta=NORM_ATOL, msg=f"prompt={prompt!r} norm={norm}"
            )

    def test_flag_returns_raw_pooled_vectors(self):
        self.assertEqual(len(self.emb_disabled), len(PROMPTS))
        for prompt, embedding in zip(PROMPTS, self.emb_disabled):
            norm = _l2_norm(embedding)
            self.assertTrue(math.isfinite(norm) and norm > 0)
            self.assertGreater(
                abs(norm - 1.0),
                NORM_ATOL,
                f"--disable-normalize-embedding should return the raw pooled "
                f"vector, but prompt={prompt!r} has L2 norm {norm}",
            )

    def test_flag_only_rescales(self):
        """Disabling normalization must not change the direction of the vector."""
        self.assertEqual(len(self.emb_default), len(PROMPTS))
        self.assertEqual(len(self.emb_disabled), len(PROMPTS))
        for prompt, default, disabled in zip(
            PROMPTS, self.emb_default, self.emb_disabled
        ):
            raw_norm = _l2_norm(disabled)
            renormalized = [v / raw_norm for v in disabled]
            cosine = sum(a * b for a, b in zip(default, renormalized))
            self.assertAlmostEqual(
                cosine,
                1.0,
                delta=COSINE_ATOL,
                msg=f"prompt={prompt!r} cosine(default, disabled/||disabled||)="
                f"{cosine}",
            )
            max_diff = max(abs(a - b) for a, b in zip(default, renormalized))
            self.assertLess(
                max_diff,
                COSINE_ATOL,
                f"prompt={prompt!r} renormalized disabled vector differs from "
                f"default by {max_diff}",
            )


if __name__ == "__main__":
    unittest.main()
