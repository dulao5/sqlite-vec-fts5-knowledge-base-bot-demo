# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Set the working directory in the container
WORKDIR /knowledge_base_bot

# 1. Install all required dependencies including build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    tar \
    git \
    build-essential \
    gettext-base \
    libsqlite3-dev \
    && rm -rf /var/lib/apt/lists/*

# 2. Build sqlite-vec from source
RUN git clone --depth 1 --branch v0.1.6 https://github.com/asg017/sqlite-vec.git \
    && cd sqlite-vec \
    && make loadable \
    && mkdir -p /usr/local/lib \
    && mv dist/vec0.so /usr/local/lib/ \
    && cd .. \
    && rm -rf sqlite-vec \
    && ldconfig

# 3. Copy requirements file and install/upgrade dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --upgrade spacy

# 4. Download the spaCy model
RUN python -m spacy download en_core_web_sm

# 5. Copy the rest of the application's code
COPY . .

# Make port 8501 available
EXPOSE 8501

# Define environment variable
ENV OPENAI_API_KEY=${OPENAI_API_KEY}

# Run the Streamlit app
CMD ["streamlit", "run", "app/main.py", "--server.port=8501", "--server.address=0.0.0.0"]