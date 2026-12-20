"""Evaluate checkpoints on the `single_image_test` tasks: one `eval_molmo2.py` run per
checkpoint and per number of tokens unmasked per pass, on the GPUs of CUDA_VISIBLE_DEVICES

    python scripts/batch_eval.py models/Molmo2-4B-SFT/step30000 results/<run>/step1000 --top_ks 1 2 3 4
"""
import argparse
import os

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("model_dirs", nargs="+", help="Checkpoints to evaluate")
# The results are tagged top_<k>; the top_k folders of earlier runs are the k = 1 cache
parser.add_argument("--top_ks", type=int, nargs="+", default=[1],
                    help="Tokens unmasked per pass, one run per value")
args = parser.parse_args()
model_dirs = args.model_dirs
top_ks = args.top_ks
remask = "top_k"

print(remask, top_ks, model_dirs)

# Get the number of GPUs available
num_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", None)
if num_gpus is not None:
    num_gpus = len(num_gpus.split(","))
else:
    raise ValueError(
        "CUDA_VISIBLE_DEVICES is not set. Please set it to the number of GPUs you want to use."
    )

for d in model_dirs:
    for k in top_ks:
        os.system(
            f"OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_TIMEOUT_MINUTES=60 "
            f"torchrun  --nproc-per-node {num_gpus} "
            f" --rdzv_endpoint=localhost:13579 "
            f"launch_scripts/eval_molmo2.py {d} "
            f"--tasks=single_image_test --save_to_checkpoint_dir --num_workers=4 --remask={remask} --top_k={k}"
            f" --load_bf16  --device_batch_size={'8b-default' if '8b' in d.lower() else '4b-default'}"
        )
