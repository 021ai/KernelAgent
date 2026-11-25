import importlib.util, json, sys, torch
import torch_musa
from kernel_case_suite import benchmark_cases

def load(path, name):
    parent = str(__import__("pathlib").Path(path).resolve().parent)
    if parent not in sys.path: sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

problem = load(sys.argv[1], "musa_problem")
optimization_target = getattr(problem, "KERNELAGENT_OPTIMIZATION_TARGET", "forward")
mode = sys.argv[2]
warmup, repeat = int(sys.argv[3]), int(sys.argv[4])
torch.manual_seed(0)
def measure(invoke):
    for _ in range(warmup): invoke()
    torch.musa.synchronize()
    samples = []
    for _ in range(3):
        start = torch.musa.Event(enable_timing=True)
        end = torch.musa.Event(enable_timing=True)
        start.record()
        for _ in range(repeat): invoke()
        end.record()
        torch.musa.synchronize()
        samples.append(start.elapsed_time(end) / repeat)
    return samples
# Single forward cases need the same contracts as their deterministic verifier.
# load_cases supplies the default case even without get_test_cases().
kernel = load(sys.argv[5], "musa_kernel").kernel_function if mode == "kernel" else None
payload = benchmark_cases(problem, kernel, "musa", optimization_target, measure)
try:
    payload["hardware"] = torch.musa.get_device_name(torch.musa.current_device())
except Exception:
    payload["hardware"] = ""
print(json.dumps(payload, allow_nan=False))
