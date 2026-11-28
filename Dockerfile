# Docker image for ML Robot Control (Jupyter / Colab local runtime + CLI scripts)
FROM tensorflow/tensorflow:2.13.0-gpu-jupyter

WORKDIR /workspace

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt && \
    jupyter serverextension enable --py jupyter_http_over_ws

COPY . /workspace

ENV PYTHONPATH=/workspace

CMD ["jupyter", "notebook", "--ip=0.0.0.0", "--no-browser", \
     "--NotebookApp.allow_remote_access=True", "--allow-root", \
     "--NotebookApp.allow_origin='https://colab.research.google.com'", \
     "--port=8888", "--NotebookApp.port_retries=0"]
