#
# 測試指令
# ncu -o profile_output -f --set full --profile-from-start off --kernel-name regex:FLASHRNNCellFusedForward python flashrnn/notebooks/run_profile.py
# --set full: Enables all metric sections. This provides the most comprehensive analysis but will take significantly longer to run because it replays the kernel multiple times.
# -o profile_output: Saves the report to profile_output.ncu-rep.
# -f: Overwrites the file if it exists.
# --kernel-name regex:FLASHRNNCellFusedForward: Filters to profile only your specific kernel, saving time and keeping the report clean.
# --profile-from-start off: Delays profiling until you explicitly start it in your code.
#

import torch
from flashrnn.flashrnn import flashrnn

device = "cuda"
dtype = torch.float32
B, T, G, H, D = 16, 1024, 4, 1, 768

Wx = torch.randn([B, T, G, H, D], device=device, dtype=dtype)
R = torch.randn([G, H, D, D], device=device, dtype=dtype)
b = torch.randn([G, H, D], device=device, dtype=dtype)

Wx0 = Wx.detach().clone().requires_grad_(True)
R0 = R.detach().clone().requires_grad_(True)
b0 = b.detach().clone().requires_grad_(True)

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

torch.cuda.cudart().cudaProfilerStart()
h = flashrnn(Wx0, R0, b0, backend="cuda_fused_custom2", dtype="float32", function="lstm")
torch.cuda.cudart().cudaProfilerStop()

print(h[0].shape, h[1].shape)