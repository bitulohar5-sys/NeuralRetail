FROM python:3.12-slim

WORKDIR /app

# Prevent pip timeout issues
RUN pip install --upgrade pip \
    && pip config set global.timeout 100

# Install dependencies
RUN pip install --no-cache-dir streamlit plotly pandas

# Copy app
COPY app/app.py /app/app.py

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
