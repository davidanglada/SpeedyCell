FROM python:3.10-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir . && useradd --uid 10001 --create-home speedycell
USER speedycell
EXPOSE 8765
ENTRYPOINT ["speedycell", "serve", "--host", "0.0.0.0", "--port", "8765"]
