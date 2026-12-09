import unittest

from sglang.test.ascend.e2e.test_npu_accuracy_utils import (
    TestNpuAccuracyTestCaseBase,
)
from sglang.test.ascend.npu_eval_accuracy_kit import _is_pr_pipeline, run_npu_pr_smoke
from sglang.test.ascend.test_ascend_utils import DEEPSEEK_CODER_V2_LITE_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=400, suite="base-b-test-2-npu-a3")
register_npu_ci(est_time=400, suite="nightly-2-npu-a3", nightly=True)
register_npu_ci(est_time=400, suite="nightly-1-npu-a5", nightly=True)

OTHER_ARGS = [
    "--trust-remote-code",
    "--attention-backend",
    "ascend",
    "--disable-cuda-graph",
    "--mem-fraction-static",
    "0.5",
    "--tp-size",
    "2",
    "--expert-parallel-size",
    "2",
    "--enable-eplb",
    "--moe-a2a-backend",
    "deepep",
    "--deepep-mode",
    "normal",
    "--eplb-algorithm",
    "deepseek",
    "--moe-dense-tp-size",
    "1",
]

ENVS = {
    "HCCL_BUFFSIZE": "1024",
}


class TestAscendMoeDenseTPSize(TestNpuAccuracyTestCaseBase):
    """Testcase: Verify that the model accuracy remains uncompromised when the parameter --moe-dense-tp-size is configured to 1.

    [Test Category] Parameter
    [Test Target] --moe-dense-tp-size, --eplb-algorithm
    """

    model = DEEPSEEK_CODER_V2_LITE_WEIGHTS_PATH
    other_args = OTHER_ARGS
    envs = ENVS
    accuracy = 0.79
    datasets = ["gsm8k"]
    few_shot_num = 5
    generation_config = {
        "max_tokens": 512,
        "temperature": 0.0,
    }
    eval_batch_size = 128
    limit = 200

    def test_gsm8k(self):
        if _is_pr_pipeline:
            run_npu_pr_smoke(self.base_url)
            return
        self.run_accuracy()


if __name__ == "__main__":
    unittest.main()
