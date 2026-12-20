FROM python:3.11-slim

WORKDIR /app
ENV PUBLIC_MODE=1 PORT=7860

COPY deploy/hf_space/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='AbhimanyuVaishnav/chakr-300m-ckpt', filename='chakr_300m_int8.pt', local_dir='checkpoints/chakr_300m')"

EXPOSE 7860
CMD ["python", "experiments/chakr_300m/web_ui.py"]
