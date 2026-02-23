# Code for Paper #1707

## Example command to run a diagnostic task
```
python run_task_batch.py \
    --patient_dir /path/to/patient_data \
    --task icd \
    --llm_model Qwen3-VL-8B-Instruct \
    --llm_endpoint https://localhost:8000/v1 \
    --vision_model Qwen3-VL-8B-Instruct \
    --vision_base_url https://localhost:8000/v1 \
    --llm_use_chat_completion
    --output_root /path/to/output
```