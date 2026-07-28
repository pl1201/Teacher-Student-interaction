FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements-ai.txt requirements-streamlit.txt ./
RUN pip install --no-cache-dir -r requirements-ai.txt -r requirements-streamlit.txt

COPY app.py ./
COPY core/ ./core/
COPY ui/ ./ui/
COPY .streamlit/ ./.streamlit/

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.baseUrlPath=streamlit", "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
