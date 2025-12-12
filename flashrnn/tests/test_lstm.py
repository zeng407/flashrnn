from itertools import product

import pytest
import torch
from flashrnn.tests.utils import model_test, check_forward
from flashrnn.tests.utils import create_inputs, flashrnn


sizes1 = {
    "batch_size": [2, 8, 16, 64],
    "head_dim": [32, 64, 512, 1024],
    "sequence_size": [1, 3],
    "num_heads": [1, 2, 4],
    "backend": ["cuda_fused", "cuda"],
}

sizes2 = {
    "batch_size": [2, 8, 16, 64],
    "head_dim": [32, 64],
    "sequence_size": [1, 3],
    "num_heads": [16, 64, 128],
    "backend": ["cuda_fused", "cuda"],
}

sizes3 = {
    "batch_size": [2],
    "head_dim": [32],
    "sequence_size": [1],
    "num_heads": [64],
    "backend": ["cuda_fused", "cuda"],
}

sizes4 = {
    "batch_size": [8, 32, 64],
    "head_dim": [512],
    "sequence_size": [1024],
    "num_heads": [1],
    "backend": ["cuda_fused", "cuda"],
}

sizes5 = {
    "batch_size": [16],
    "head_dim": [768],
    "sequence_size": [1024],
    "num_heads": [1],
    "backend": ["cuda_fused_custom"],
}

# size_combinations = (
#     [dict(zip(sizes1.keys(), vals)) for vals in product(*sizes1.values())]
#     + [dict(zip(sizes2.keys(), vals)) for vals in product(*sizes2.values())]
#     + [dict(zip(sizes3.keys(), vals)) for vals in product(*sizes3.values())]
#     + [dict(zip(sizes4.keys(), vals)) for vals in product(*sizes4.values())]
# )
size_combinations = (
    [dict(zip(sizes5.keys(), vals)) for vals in product(*sizes5.values())]
)


class TestLSTM:
    @pytest.mark.parametrize("size_combination", size_combinations)
    def test_sizes_float32(self, size_combination):
        try:
            assert model_test(
                function="lstm",
                dtype=torch.float32,
                tensor_compare_kwargs={"atol": 0.1, "rtol": 0.2},
                **size_combination,
            )
        except ValueError:
            pass

    def test_fixed_values_debug(self):
        """
        使用固定的數值進行測試，方便除錯 Backward 誤差。
        """
        # 1. 設定極小的維度，方便觀察數值
        B, S, H = 16, 32, 32  # Batch=16, Seq=16, Hidden=32 (Increased to satisfy kernel constraints)
        dtype = torch.float32
        device = "cuda"
        
        print(f"\n=== Running Fixed Value Debug Test (B={B}, S={S}, H={H}) ===")

        # 2. 建立固定的輸入資料
        # Wx: [B, S, 4, 1, H] (4 gates: i, f, g, o)
        # 使用 arange 讓每個數值都不同，方便抓出索引錯誤 (Indexing bugs)
        Wx_data = torch.arange(B * S * 4 * H, dtype=dtype, device=device).reshape(B, S, 4, 1, H) * 0.01
        
        # R: [4, 1, H, H] - Recurrent weights
        # 設為單位矩陣或簡單常數，避免數值爆炸
        R_data = torch.eye(H, dtype=dtype, device=device).reshape(1, 1, H, H).repeat(4, 1, 1, 1) * 0.1
        
        # b: [4, 1, H] - Bias
        b_data = torch.zeros((4, 1, H), dtype=dtype, device=device)

        # 3. 準備兩組完全一樣的變數 (一組給 Custom，一組給 Reference)
        # Custom Group
        Wx_custom = Wx_data.clone().detach().requires_grad_(True)
        R_custom = R_data.clone().detach().requires_grad_(True)
        b_custom = b_data.clone().detach().requires_grad_(True)

        # Reference Group (使用 vanilla 或 cuda 作為對照組)
        Wx_ref = Wx_data.clone().detach().requires_grad_(True)
        R_ref = R_data.clone().detach().requires_grad_(True)
        b_ref = b_data.clone().detach().requires_grad_(True)

        # 4. 執行 Forward
        # Custom
        out_custom, _ = flashrnn(
            Wx_custom, R_custom, b_custom, 
            function="lstm", backend="cuda_fused_custom", dtype="float32"
        )
        
        # Reference (使用 vanilla 比較準確，或是原本的 cuda)
        out_ref, _ = flashrnn(
            Wx_ref, R_ref, b_ref, 
            function="lstm", backend="vanilla", dtype="float32" # 或 "cuda"
        )

        # 檢查 Forward 誤差
        diff_fw = (out_custom - out_ref).abs().max().item()
        print(f"Forward Max Diff: {diff_fw}")
        
        # 如果 Forward 就錯了，先印出來看
        if diff_fw > 1e-4:
            print("Custom Output (First 2 elements):\n", out_custom[0, 0, 0, 0, :2])
            print("Ref Output (First 2 elements):\n", out_ref[0, 0, 0, 0, :2])

        # 5. 執行 Backward
        loss_custom = out_custom.sum()
        loss_custom.backward()

        loss_ref = out_ref.sum()
        loss_ref.backward()

        # 6. 檢查 Backward 誤差 (Gradient)
        grad_Wx_diff = (Wx_custom.grad - Wx_ref.grad).abs().max().item()
        grad_R_diff = (R_custom.grad - R_ref.grad).abs().max().item()
        grad_b_diff = (b_custom.grad - b_ref.grad).abs().max().item()

        print(f"Grad Wx Max Diff: {grad_Wx_diff}")
        print(f"Grad R  Max Diff: {grad_R_diff}")
        print(f"Grad b  Max Diff: {grad_b_diff}")

        # 斷言檢查 (可以根據需要調整容許值)
        assert diff_fw < 1e-3, f"Forward mismatch: {diff_fw}"
        assert grad_Wx_diff < 1e-3, f"Grad Wx mismatch: {grad_Wx_diff}"
        assert grad_R_diff < 1e-3, f"Grad R mismatch: {grad_R_diff}"
        assert grad_b_diff < 1e-3, f"Grad b mismatch: {grad_b_diff}"

    @pytest.mark.parametrize(
        "size_combination",
        [
            size_combination
            for size_combination in size_combinations
            if size_combination["num_heads"] == 1
        ],
    )
    def test_torch_lstm(self, size_combination):
        B, S, H = (
            size_combination["batch_size"],
            size_combination["sequence_size"],
            size_combination["head_dim"],
        )
        Wx, R, b = create_inputs(
            function="lstm", create_states=False, **size_combination
        )
        x_ = torch.randn([B, S, H], dtype=torch.float32, device=Wx.device)
        lstm = torch.nn.LSTM(
            H,
            H,
            num_layers=1,
            bias=True,
            batch_first=True,
            bidirectional=False,
            device=Wx.device,
        )

        def lstm_functional(x):
            Wx, R, b = create_inputs(
                function="lstm", create_states=False, **size_combination
            )
            with torch.no_grad():
                Wx_ = x @ lstm.weight_ih_l0.transpose(0, 1)
                R_ = lstm.weight_hh_l0.clone().detach()
                b_ = lstm.bias_hh_l0.clone().detach() + lstm.bias_ih_l0.clone().detach()
            Wx = Wx_.reshape(Wx.shape)
            R = R_.reshape(R.shape)
            b = b_.reshape(b.shape)
            return flashrnn(
                Wx, R, b, function="lstm", dtype="float32", backend="vanilla"
            )[0][0, :, :, 0]

        def lstm_torch(x):
            return lstm(x)[0]

        assert check_forward(
            lstm_functional,
            lstm_torch,
            x_,
            show_plot_diff=False,
            atol=0.001,
            rtol=0.002,
        )

    @pytest.mark.parametrize("size_combination", size_combinations)
    @pytest.mark.skip
    def test_sizes_float16(self, size_combination):
        try:
            assert model_test(
                function="lstm",
                dtype=torch.float16,
                tensor_compare_kwargs={"atol": 0.1, "rtol": 0.2},
                **size_combination,
            )
        except ValueError:
            pass

    @pytest.mark.parametrize("size_combination", size_combinations)
    @pytest.mark.skip
    def test_sizes_bfloat16(self, size_combination):
        try:
            assert model_test(
                function="lstm",
                dtype=torch.bfloat16,
                tensor_compare_kwargs={"atol": 0.2, "rtol": 0.4},
                # tensor_compare_kwargs={"atol": 0.6, "rtol": 1.2},
                **size_combination,
            )
        except ValueError:
            pass


if __name__ == "__main__":
    model_test(
        function="lstm",
        dtype=torch.bfloat16,
        tensor_compare_kwargs={"atol": 0.05, "rtol": 0.2},
        **size_combinations[36],
    )
